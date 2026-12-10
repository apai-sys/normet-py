import Foundation

/// A saved analysis session: the table, every step's settings and the result
/// files the app was showing. Written as JSON so an analyst can read it and a
/// later version can still open it; the Qt window's joblib session is its own
/// shape and is not read here.
struct SessionState: Codable, Sendable, Equatable {
    var version = 1
    var panel: String?
    var tablePath: String?
    var sourcePath: String?
    var exclusionText = ""
    var target = ""
    var covariates: [String] = []
    var timeVariables: [String] = []
    var backend = "lightgbm"
    var lightgbm = LightGBMSettings()
    var flaml = FlamlSettings()
    var split = SplitSettings()
    var samples = 100
    var normaliseEngine = "standard"
    var normaliseIntegration = "auto"
    var normaliseStrata = 160
    var crossfitFolds = 5
    var normaliseAuto = false
    var normaliseConvergenceMetric = "series"
    var normaliseTolerance = ""
    var normaliseStreak = 0
    var normaliseBatchSize = 100
    var normaliseMaxSamples = 5000
    var resampleOverrides: [String: Bool] = [:]
    var poolSource = "record"
    var poolPath: String?
    var oxO3Column = ""
    var oxNO2Column = ""
    var oxNOColumn = ""
    var oxUnit = "ug_m3"
    var regimePrecursors: [String] = []
    var pathThermalVars: [String] = []
    var pathConditionalK = 0
    var pathLogTransform = true
    var pathDecoupleDirectThermal = false
    var pathHeatingBase = ""
    var tracerColumn = ""
    var tracerBgMode = "quantile"
    var simexNoisyVar = ""
    var simexNoiseSD = 0.35
    var simexNoiseMode = "multiplicative"
    var simexExtrap = "quadratic"
    var simexReplicates = 8
    var simexErrorAutocorr = 0.0
    var decomposeMethod = "emission"
    var decomposeAttribution = "auto"
    var decomposeGroups = ""
    var decomposeInteractions = false
    var decomposeEngine = "automl"
    var decomposeEstimate = "level"
    var chronosMode = "deweather"
    var chronosEstimate = "level"
    var chronosLogTransform = false
    var chronosPairing = "auto"
    var chronosPointEstimate = "median"
    var chronosDebiasResidual = false
    var chronosGateSurprise = false
    var chronosSurpriseTau = 1.0
    var chronosDraws = 8
    var chronosDevice = "auto"
    var chronosModelPath: String?
    var finetuneMode = "lora"
    var finetuneSteps = 1000
    var finetuneOutput: String?
    var saveEstimatorOutput: String?
    var imputeColumn = ""
    var imputeDirection = "bidirectional"
    var imputeMaxGap = 0
    var imputeUseMet = true
    var screenMaxValue = 0.0
    var screenFlatline = 6
    var screenIQRRule = 0.0
    var screenMetBounds = true
    var screenGroup = ""
    var screenNegative = "nan"
    var lagDriver = ""
    var lagMaxLag = 48
    var lagPrewhiten = true
    var figureKind = "normalise"
    var figurePreset = "elsevier"
    var figureWidth = 0.0
    var figureHeight = 0.0
    var figureFormat = "pdf"
    var rollingWindowDays = 14
    var rollingStepDays = 7
    var multiscaleFastDays = 14
    var multiscaleMesoDays = 90
    var multiscaleSlowDays = 365
    var multiscaleSamples = 100
    var benchFamily = "F1_additive"
    var benchDays = 180
    var networkPanelPath: String?
    var networkDateCol = ""
    var networkUnitCol = ""
    var networkValueCol = ""
    var networkSamples = 60
    // The Network page's site embedding diagnostics: the same pooled table,
    // a Chronos vector per site, and the curve/projection that describe
    // the space. A 0 context takes the record's own length.
    var embedContextLength = 0
    var embedGroupCol = ""
    var embedKMin = 2
    var embedKMax = 11
    var embedMetric = "euclidean"
    var embedProjection = "pca"
    var embedSeed = 0
    var panelPath: String?
    var treatedUnit = ""
    var cutoff = ""
    var footprintSpecs = ""
    var transportSeries: String?
    var metHead = "gam"
    var cvFolds = 5
    var cvGap = 0
    var polarValue = "value"
    var polarWindDirection = "wd"
    var polarWindSpeed = "ws"
    var polarStatistic = "mean"
    var metSite = ""
    var metLat = ""
    var metLon = ""
    var metFrom = "2020-01-01"
    var metTo = "2020-12-31"
    var stationProvider = "uk"
    var stationSource = "aurn"
    var stationCountry = ""
    var stationKey = ""
    var stationPollutants = "PM2.5, NO2, O3"
    var stationCodes = ""
    var stationFrom = ""
    var stationTo = ""
    var stationMet = "openmeteo"
    var runArchive: String?
    var cycleColumn = ""
    var reportRun: String?
    var assistantProviderId = ""
    var assistantModel = ""
    var assistantEffort = "auto"
    var assistantKey = ""
    var assistantBaseURL = ""
    var language = "en"
    var enginePath = ""
    var backtestHorizon = 0
    var backtestStride = 0
    var backtestCalibrate = false
    var backtestCalibrationFrac = 0.5
    var clusterTdumps = ""
    var clusterMetric = "euclidean"
    var clusterUseRust = false
    var clusterCount = 0
    var clusterMinHours = 0
    var clusterSummarise = true
    var seriesColumn = "normalised"
    var trendSeasonal = "auto"
    var trendSegments = 1
    var trendBootstrap = 1000
    var trendAggregate = "none"
    var trendScheme = "moving"
    var trendEstimator = "ols"
    var trendBlock = 0
    var trendSeed = 0
    var eventsMethod = "iqr"
    var eventsK = 3.0
    var eventsAlpha = 0.01
    var eventsMinLength = 3
    var eventsDirection = "both"
    var normalisedPath: String?
    var latestRun: String?
    var latestResultRun: String?
    var runStatisticsPath: String?
    var decompositionPath: String?
    /// The interactions summary `--interactions` wrote; the Shapley
    /// figure reads the two matrices beside it.
    var decompositionInteractionsPath: String?
    var eventsPath: String?
    var eventScorePath: String?
    var reportPath: String?

    // The step dials the engine accepts but the first session shape did
    // not carry: screening bounds, lag order, Chronos windows and the
    // draw bank, the chemistry and DML options, and the report/figure
    // print controls. All appended so the original order never changes.
    var screenMinValue = 0.0
    var screenBounds = ""
    var lagMaxAR = 24
    var lagAlpha = 0.05
    var lagFreq = ""
    var imputeQuantiles = ""
    var imputeCalibrate = false
    var chronosContextLength = 0
    var chronosPredictionLength = 0
    var chronosQuantiles = ""
    var chronosSaveBank = false
    var chronosBankPath: String?
    var finetuneBatchSize = 0
    var finetuneLearningRate = 0.0
    var backtestPredictions = false
    var figureDPI = 0
    var figureTitle = ""
    var figureShowTSV = false
    /// Draw the signed-mean interaction matrix instead of the temporal σ.
    var figureShapleyMean = false
    /// Letter the print figure's panels a b c.
    var figurePanelLetters = false
    /// The lettering: a b c, (a) (b) (c), A B C or (A) (B) (C).
    var figurePanelStyle = "a"
    var figurePanelBold = true
    /// The first panel's letter, for a composite's later panels.
    var figurePanelStart = "a"
    /// Write chemical formulas as chemistry writes them.
    var figureFormulas = true
    /// Where every legend sits; empty keeps the layout's place.
    var figureLegendLoc = ""
    var figureLegendColumns = 0
    var figureLegendSize = 0.0
    /// "keep", "on" or "off": the legends' frame.
    var figureLegendFrame = "keep"
    var figureLineWidth = 0.0
    var figureMarkerSize = 0.0
    var figureTickSize = 0.0
    /// The tick labels' rotation; empty keeps their own (0 turns them flat).
    var figureTickRotation = ""
    /// Where every colour bar stands; empty keeps it where drawn.
    var figureColorbarLoc = ""
    var figureColorbarWidth = 0.0
    var figureColorbarHeight = 0.0
    var networkFactors = 1
    var worldTargets = ""
    var worldModelBackend = "separable"
    var worldModelSamples = 0
    var worldModelMethod = "auto"
    var worldModelInteractions = false
    var worldModelUnpaired = false
    var worldModelBackground = "none"
    var worldModelSeed = 0
    var worldRolloutStart = ""
    var worldRolloutEnd = ""
    var worldRolloutScenario = ""
    var worldRolloutScale = 1.0
    var worldRolloutShifts = ""
    var worldRolloutSpeciesScale = ""
    var worldRolloutBoots = 0
    var worldRolloutBlockHours = 24
    var worldRolloutCarryover = true
    var chemCutoffDays = 0.0
    var chemSplits = 0
    var chemLogTransform = false
    var chemUnpaired = false
    var chemWritePairs = false
    var eventsAdaptive = false
    var eventsContextLength = 0
    var eventsPredictionLength = 0
    var normaliseControlVariates = false
    var normaliseBlockMode = "independent"
    var normaliseBlockHours = 0
    var normaliseDMLCutoffDays = 0.0
    var normaliseDMLHarmonics = 0
    var decomposePermutations = 0
    var rollingSamples = 100
    var pdpVariables = ""
    var pdpGridPoints = 50
    var pdpKind = "pdp"
    var pdpBins = 20
    /// The in-context dependence card: the live Chronos model, not an archive.
    var chronosPDPVars = ""
    var chronosPDPAnchors = 8
    var chronosPDPGrid = 25
    var chronosPDPHorizon = 0
    var chronosPDPRange = "0.01,0.99"
    var chronosPDPPastOnly = ""
    var attentionAnchor = ""
    var attentionHorizon = 0
    var attentionPastOnly = ""
    var attentionLayers = "all"
    var uncertaintyModels = 5
    var uncertaintyBackend = "lightgbm"
    var uncertaintyResample = ""
    var uncertaintySeed = 0
    var uncertaintyCores = 0
    var uncertaintyModelConfig = ""
    var benchLambda = 0.5
    var benchFloorQuantile = 0.0
    var benchSeed = 0
    var benchEventStartDay = 0
    var benchEventDurationDays = 0
    var benchEventReductionPct = 0.0
    var benchTrendPct = 0.0
    var benchNoiseSD = 0.0
    var benchShuffle = true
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
    var reportTitle = ""
    var reportFormat = "html"
    /// Attach the figure laid out for print to the HTML report. The file's
    /// own format decides whether a browser can show it, so the flag only
    /// takes effect for a PNG/JPEG/SVG/GIF/WebP figure and an HTML report.
    var reportEmbedFigure = false
    var scmBackend = "ascm"
    var scmDonors = ""
    var scmDateCol = ""
    var scmUnitCol = ""
    var scmOutcomeCol = ""
    var scmCovariates = ""
    var scmResampleVars = ""
    var scmDeweatherMethod = "dml"
    var scmSpilloverColumn = ""

    // The optional dials of the inversion, cluster, separability and met-feature
    // steps; appended as a block so the original order never changes.
    var invertDateCol = ""
    var invertUnitCol = ""
    var invertValueCol = ""
    var invertRegionCols = ""
    var invertSpatialAlpha = 0.0
    var invertSpatialScaleKm = 0.0
    var invertBootstraps = 0
    var invertSeed = 0
    var clusterSite = ""
    var clusterMaxClusters = 0
    var clusterPoints = 0
    var clusterZScale = 0.0
    var clusterTolerance = ""
    var clusterDateCol = ""
    var separabilityNonlinear = true
    var separabilitySeed = 0
    var metFeatureGroup = ""
    var metFeatureTau = 12.0
    var metFeatureTempUnit = "auto"
    var rollingCores = 0
    var benchStartDate = ""
    var benchFrequency = "h"
    var scmPlaceboPlace = "space"
    var scmPlaceboEvery = 7
    var scmPlaceboPath: String?
    var scmLatCol = ""
    var scmLonCol = ""
    var scmConformalPerm = 1000
    var scmPretrendAlpha = 0.05
    var scmUncertaintyMethod = "jackknife"
    var scmUncertaintyB = 200
    var scmSimilarityKeep = 10
    var scmSimilarityMethod = "embedding"
    var scmDonutRadii = "0,25,50,100"
    var scmDonutMinDonors = 3
    var scmScreenMinKm = ""
    var scmScreenMaxKm = ""
    var scmScreenSectors = ""
    var scmScreenNSectors = 8
    var scmPrepareMinCoverage = 0.65
    var scmPrepareFreq = "D"
    var scmHonestMethod = "relative_magnitude"
    var scmHonestCI = 0.95
    var scmHonestHorizon = 0
    var scmHonestGrid = ""
    var scmStaggeredTreated = ""
    var scmStaggeredCutoffs = ""
    var scmStaggeredIncludeNYT = false
    var scmStaggeredHorizon = 0
    var scmStaggeredBackend = "scm"
    var scmMLBackend = "flaml"
    var scmMLBudget = 0
    var scmBayesDraws = 1000
    var scmPlaceboMinPre = 30
    var scmConformalRefit = false
    var trajPrefix = "traj_"
    var trajPhysics = true
    var trajMinHours = 0
    var trajRegionFile: String?
    var trajRegionFiles = ""
    var footprintBLHCoupled = true
    var footprintDecayHours = ""
    var footprintScavenging = ""
    var physicsBLHFactor = ""
    var physicsMinBLH = ""
    var physicsFallbackOn = true
    var physicsFallbackHeight = 1500.0
    var physicsHorizons = false
    var receptorSeries: String?
    var receptorValueCol = "value"
    var receptorMethod = "wcwt"
    var receptorGridRes = 0.5
    var receptorMinCount = 1
    var inversionMatrix: String?
    var inversionSeries: String?
    var inversionValueCol = ""
    var inversionAlpha = ""
    var inversionNonNegative = true
    var inversionBootstraps = 0
    var inversionSeed = 0
    var inversionWindowDays = ""
    var inversionStepDays = ""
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
    var hysplitSiteList = ""
    var hysplitHeights = ""
    var hysplitDiagPressure = true
    var hysplitDiagRainfall = true
    var hysplitDiagBLH = true
    var hysplitDiagRH = true
    var hysplitDiagTemp = true
    var gdasOnMissing = "warn"

    // The results a session was showing, not only its settings: each
    // file is re-read through the same reader the finished job uses.
    var imputePath: String?
    var imputeFilled = 0
    var screenPath: String?
    var lagSummaryPath: String?
    var clusterSummaryPath: String?
    var clusterCentroidsPath: String?
    var clusterLabelsPath: String?
    var clusterTSVPath: String?
    var backtestPath: String?
    var backtestSummary = ""
    var backtestPredictionsPath: String?
    var figurePath: String?
    var figureReport = ""
    var scmPath: String?
    var scmAllSummaryPath: String?
    var scmAllPseudoP: Double?
    var scmAllRank: Int?
    var scmAllUnits = 0
    var scmConformalATT: Double?
    var scmConformalLow: Double?
    var scmConformalHigh: Double?
    var scmConformalP: Double?
    var scmConformalPost = 0
    var scmEventStudyPath: String?
    var scmEventStudyPre = 0
    var scmEventStudyPost = 0
    var scmPretrendVerdict = ""
    var scmPretrendP: Double?
    var scmPretrendDrift: Double?
    var scmPretrendN = 0
    var scmHonestPath: String?
    var scmHonestPoints: [SCMHonestPoint] = []
    var scmHonestATT: Double?
    var scmHonestSE: Double?
    var scmHonestBreakdownM: Double?
    var scmHonestBreakdownMID: Double?
    var scmHonestReference: Double?
    var scmHonestPre = 0
    var scmHonestPost = 0
    /// The restriction class and level the bounds were actually fitted
    /// with; the dials above may have been edited since, and the print
    /// figure must name the result, not the draft.
    var scmHonestMethodDone = ""
    var scmHonestCIDone: Double?
    var scmStaggeredPath: String?
    var scmStaggeredUnits = 0
    var scmStaggeredEffect: Double?
    var scmStaggeredP: Double?
    var scmStaggeredMedian: Double?
    var scmStaggeredEventsPath: String?
    var scmStaggeredPoints: [StaggeredEventPoint] = []
    var worldModelPath: String?
    var worldRolloutPath: String?
    var worldRolloutSummaryPath: String?
    var worldRolloutSpecies: [String] = []
    var worldRolloutSteps = 0
    var worldRolloutPrimary = ""
    var worldRolloutMeanDiff: Double?
    var worldRolloutPct: Double?
    var worldRolloutCertRC: Double?
    var worldRolloutCertRho: Double?
    var worldRolloutCertReduction: Double?
    var worldRolloutCertReliable = false
    var scmLooPath: String?
    var scmUncertaintyPath: String?
    var scmUncertaintyMethodDone = ""
    var scmUncertaintyPct: Double?
    var scmUncertaintyATT: Double?
    var scmUncertaintyPost = 0
    var scmSimilarityPath: String?
    var scmSimilarityUnits: [String] = []
    var scmSpatialPath: String?
    var scmSpatialOffsetKm: Double?
    var scmSpatialBearing: Double?
    var scmSpatialFraction: Double?
    var scmSpatialPlaced = 0
    var scmSpatialMissing = 0
    var scmDonutPath: String?
    var scmDonutPoints: [SCMDonutPoint] = []
    var scmScreenPath: String?
    var scmScreenKept: [String] = []
    var scmScreenDropped: [String] = []
    var scmPreparedPath: String?
    var scmPreparedUnits = 0
    var scmPreparedRowsPerUnit = 0
    var scmPreparedDonorRatio: Double?
    var trajectoryFeaturesPath: String?
    var trajectoryFeaturesRows = 0
    var trajectoryFeaturesCount = 0
    var receptorGridPath: String?
    var receptorGridMethodDone = ""
    var receptorGridMatched = 0
    var receptorGridCells = 0
    var footprintPath: String?
    var footprintTimes = 0
    var footprintRegions: [String] = []
    var sourceInversionPath: String?
    var sourceInversionContributionsPath: String?
    var sourceInversionRollingPath: String?
    var sourceInversionIntercept: Double?
    var sourceInversionAlpha: Double?
    var sourceInversionR2: Double?
    var sourceInversionRMSE: Double?
    var sourceInversionNObs = 0
    var sourceInversionTop = ""
    var sourceInversionTopShare: Double?
    var sourceInversionRegionsCount = 0
    var hysplitFeaturesPath: String?
    var hysplitFeaturesRows = 0
    var hysplitFeaturesCount = 0
    var hysplitSites = 0
    var hysplitTdumps = 0
    var gdasMissing: [String] = []
    var gdasKnown = true
    var gdasHave = 0
    var benchmarkSeriesPath: String?
    var benchmarkScoresPath: String?
    var benchWMPath: String?
    var benchWMSummaryPath: String?
    var benchWMRows = 0
    var benchWMFamiliesDone: [String] = []
    var benchWMMethodsDone: [String] = []
    var benchWMSweep = false
    var benchWMBest: [WorldBenchBest] = []
    var chronosPDPPath: String?
    var chronosPDPCurves: [PDPCurve] = []
    var chronosPDPVariablesDone: [String] = []
    var chronosPDPRows = 0
    var chronosPDPAnchorsUsed = 0
    var attentionPath: String?
    var attentionTimePath: String?
    var attentionSummaryPath: String?
    var attentionGroups: [AttentionShare] = []
    var attentionTimeSeries: SeriesPayload?
    var attentionTargetShare: Double?
    var attentionCovariateShare: Double?
    var attentionNLayers = 0
    var attentionContextPatches = 0
    var attentionOutputPatches = 0
    var attentionAnchorUsed = ""
    var embedVectorsPath: String?
    var embedSilhouettePath: String?
    var embedProjectionPath: String?
    var embedSummaryPath: String?
    var embedSites = 0
    var embedDims = 0
    var embedKScores = 0
    var embedContextUsed = 0
    var embedPoints: [EmbedPoint] = []
    var embedGroups: [String] = []
    var embedSilhouette: SeriesPayload?
    var stationListPath: String?
    var stationListRows = 0
    var stationDataPath: String?
    var stationDataRows = 0
    var stationDataStations = 0
    var stationDataPollutants: [String] = []
    /// The working table's timestamp column when it is not `date`; empty
    /// auto-detects it. A YAML config every config-taking job reads, if set.
    var dateColumn = ""
    var configPath = ""
}

extension SessionState {
    /// A session is a file a person keeps across app versions, so a key an older
    /// version did not write decodes to its default rather than failing the file;
    /// a key of the wrong type is still an error.
    private enum CodingKeys: String, CodingKey {
        case version, panel, tablePath, sourcePath, exclusionText, target, covariates
        case timeVariables, backend, lightgbm, flaml, split, samples
        case normaliseEngine, normaliseIntegration, normaliseStrata, crossfitFolds
        case resampleOverrides
        case normaliseAuto, normaliseConvergenceMetric, normaliseTolerance
        case normaliseStreak, normaliseBatchSize, normaliseMaxSamples
        case poolSource, poolPath, oxO3Column, oxNO2Column, oxNOColumn, oxUnit
        case regimePrecursors, decomposeMethod, decomposeAttribution, decomposeGroups
        case pathThermalVars, pathConditionalK, pathLogTransform
        case pathDecoupleDirectThermal, pathHeatingBase
        case tracerColumn, tracerBgMode
        case simexNoisyVar, simexNoiseSD, simexNoiseMode, simexExtrap, simexReplicates
        case simexErrorAutocorr
        case decomposeInteractions, seriesColumn, trendSeasonal, trendSegments
        case decomposeEngine, decomposeEstimate
        case chronosMode, chronosEstimate, chronosLogTransform, chronosGateSurprise
        case chronosPairing, chronosPointEstimate, chronosDebiasResidual
        case chronosSurpriseTau, chronosDraws, chronosDevice, chronosModelPath
        case finetuneMode, finetuneSteps, finetuneOutput, saveEstimatorOutput
        case imputeColumn, imputeDirection, imputeMaxGap, imputeUseMet
        case screenMaxValue, screenFlatline, screenIQRRule, screenMetBounds
        case screenGroup, screenNegative, lagDriver, lagMaxLag, lagPrewhiten
        case figureKind, figurePreset, figureWidth, figureHeight, figureFormat
        case rollingWindowDays, rollingStepDays, multiscaleFastDays, multiscaleMesoDays
        case multiscaleSlowDays, multiscaleSamples, benchFamily, benchDays
        case networkPanelPath, networkDateCol, networkUnitCol, networkValueCol
        case networkSamples, panelPath, treatedUnit, cutoff
        case embedContextLength, embedGroupCol, embedKMin, embedKMax
        case embedMetric, embedProjection, embedSeed
        case footprintSpecs, transportSeries, metHead, cvFolds, cvGap
        case polarValue, polarWindDirection, polarWindSpeed, polarStatistic
        case metSite, metLat, metLon, metFrom, metTo
        case stationProvider, stationSource, stationCountry, stationKey
        case stationPollutants, stationCodes, stationFrom, stationTo, stationMet
        case runArchive, cycleColumn, reportRun
        case assistantProviderId, assistantModel, assistantEffort, assistantKey
        case assistantBaseURL, language, enginePath
        case backtestHorizon, backtestStride, backtestCalibrate, backtestCalibrationFrac
        case clusterTdumps, clusterMetric, clusterUseRust, clusterCount, clusterMinHours
        case clusterSummarise
        case trendBootstrap, trendAggregate, trendScheme, trendEstimator, trendBlock
        case trendSeed
        case eventsMethod, eventsK, eventsAlpha, eventsMinLength, eventsDirection
        case normalisedPath, latestRun, latestResultRun, runStatisticsPath
        case decompositionPath, decompositionInteractionsPath
        case eventsPath, eventScorePath, reportPath
        case screenMinValue, screenBounds, lagMaxAR, lagAlpha, lagFreq
        case imputeQuantiles, imputeCalibrate
        case chronosContextLength, chronosPredictionLength, chronosQuantiles
        case chronosSaveBank, chronosBankPath
        case finetuneBatchSize, finetuneLearningRate, backtestPredictions
        case figureDPI, figureTitle, figureShowTSV, figureShapleyMean, figurePanelLetters
        case figurePanelStyle, figurePanelBold, figurePanelStart, figureFormulas
        case figureLegendLoc, figureLegendColumns, figureLegendSize, figureLegendFrame
        case figureLineWidth, figureMarkerSize, figureTickSize, figureTickRotation
        case figureColorbarLoc, figureColorbarWidth, figureColorbarHeight
        case networkFactors
        case worldTargets, worldModelBackend, worldModelSamples, worldModelMethod
        case worldModelInteractions, worldModelUnpaired, worldModelBackground, worldModelSeed
        case worldRolloutStart, worldRolloutEnd, worldRolloutScenario
        case worldRolloutScale, worldRolloutShifts, worldRolloutSpeciesScale
        case worldRolloutBoots, worldRolloutBlockHours, worldRolloutCarryover
        case chemCutoffDays, chemSplits, chemLogTransform, chemUnpaired
        case chemWritePairs
        case eventsAdaptive, eventsContextLength, eventsPredictionLength
        case normaliseControlVariates, normaliseBlockMode, normaliseBlockHours
        case normaliseDMLCutoffDays, normaliseDMLHarmonics, decomposePermutations
        case rollingSamples, pdpVariables, pdpGridPoints, pdpKind, pdpBins
        case chronosPDPVars, chronosPDPAnchors, chronosPDPGrid, chronosPDPHorizon
        case chronosPDPRange, chronosPDPPastOnly
        case attentionAnchor, attentionHorizon, attentionPastOnly, attentionLayers
        case uncertaintyModels, uncertaintyBackend
        case uncertaintyResample, uncertaintySeed, uncertaintyCores, uncertaintyModelConfig
        case benchLambda, benchFloorQuantile, benchSeed, benchEventStartDay
        case benchEventDurationDays, benchEventReductionPct, benchTrendPct
        case benchNoiseSD, benchShuffle, reportTitle, reportFormat, reportEmbedFigure
        case benchWMKind, benchWMFamilies, benchWMLambdas, benchWMMethods
        case benchWMDays, benchWMSamples, benchWMNoise, benchWMSeed
        case scmBackend, scmDonors, scmDateCol, scmUnitCol, scmOutcomeCol
        case scmCovariates, scmResampleVars, scmDeweatherMethod, scmSpilloverColumn
        case invertDateCol, invertUnitCol, invertValueCol, invertRegionCols
        case invertSpatialAlpha, invertSpatialScaleKm, invertBootstraps, invertSeed
        case clusterSite, clusterMaxClusters, clusterPoints, clusterZScale
        case clusterTolerance, clusterDateCol
        case separabilityNonlinear, separabilitySeed
        case metFeatureGroup, metFeatureTau, metFeatureTempUnit
        case rollingCores, benchStartDate, benchFrequency
        case scmPlaceboPlace, scmPlaceboEvery, scmPlaceboPath
        case scmLatCol, scmLonCol, scmConformalPerm, scmPretrendAlpha
        case scmUncertaintyMethod, scmUncertaintyB, scmSimilarityKeep
        case scmSimilarityMethod, scmDonutRadii, scmDonutMinDonors
        case scmScreenMinKm, scmScreenMaxKm, scmScreenSectors, scmScreenNSectors
        case scmPrepareMinCoverage, scmPrepareFreq
        case scmHonestMethod, scmHonestCI, scmHonestHorizon, scmHonestGrid
        case scmStaggeredTreated, scmStaggeredCutoffs, scmStaggeredIncludeNYT
        case scmStaggeredHorizon, scmStaggeredBackend
        case scmMLBackend, scmMLBudget, scmBayesDraws, scmPlaceboMinPre, scmConformalRefit
        case trajPrefix, trajPhysics, trajMinHours, trajRegionFile, trajRegionFiles
        case footprintBLHCoupled, footprintDecayHours, footprintScavenging
        case physicsBLHFactor, physicsMinBLH, physicsFallbackOn
        case physicsFallbackHeight, physicsHorizons
        case receptorSeries, receptorValueCol, receptorMethod
        case receptorGridRes, receptorMinCount
        case inversionMatrix, inversionSeries, inversionValueCol
        case inversionAlpha, inversionNonNegative, inversionBootstraps, inversionSeed
        case inversionWindowDays, inversionStepDays
        case hysplitExec, hysplitMetDir, hysplitWorkDir
        case hysplitFrom, hysplitTo, hysplitStepH, hysplitLat, hysplitLon
        case hysplitHeight, hysplitHoursBack, hysplitWorkers, hysplitMinHours
        case hysplitSiteList, hysplitHeights, hysplitDiagPressure, hysplitDiagRainfall
        case hysplitDiagBLH, hysplitDiagRH, hysplitDiagTemp
        case gdasOnMissing
        case imputePath, imputeFilled, screenPath, lagSummaryPath
        case clusterSummaryPath, clusterCentroidsPath, clusterLabelsPath
        case clusterTSVPath, backtestPath, backtestSummary
        case backtestPredictionsPath
        case figurePath, figureReport, scmPath
        case scmAllSummaryPath, scmAllPseudoP, scmAllRank, scmAllUnits
        case scmConformalATT, scmConformalLow, scmConformalHigh
        case scmConformalP, scmConformalPost
        case scmEventStudyPath, scmEventStudyPre, scmEventStudyPost
        case scmPretrendVerdict, scmPretrendP, scmPretrendDrift, scmPretrendN
        case scmHonestPath, scmHonestPoints, scmHonestATT, scmHonestSE
        case scmHonestBreakdownM, scmHonestBreakdownMID, scmHonestReference
        case scmHonestPre, scmHonestPost, scmHonestMethodDone, scmHonestCIDone
        case scmStaggeredPath, scmStaggeredUnits, scmStaggeredEffect
        case scmStaggeredP, scmStaggeredMedian, scmStaggeredEventsPath
        case scmStaggeredPoints
        case worldModelPath, worldRolloutPath, worldRolloutSummaryPath
        case worldRolloutSpecies, worldRolloutSteps, worldRolloutPrimary
        case worldRolloutMeanDiff, worldRolloutPct
        case worldRolloutCertRC, worldRolloutCertRho, worldRolloutCertReduction
        case worldRolloutCertReliable
        case scmLooPath
        case scmUncertaintyPath, scmUncertaintyMethodDone
        case scmUncertaintyPct, scmUncertaintyATT, scmUncertaintyPost
        case scmSimilarityPath, scmSimilarityUnits, scmSpatialPath
        case scmSpatialOffsetKm, scmSpatialBearing, scmSpatialFraction
        case scmSpatialPlaced, scmSpatialMissing
        case scmDonutPath, scmDonutPoints
        case scmScreenPath, scmScreenKept, scmScreenDropped
        case scmPreparedPath, scmPreparedUnits, scmPreparedRowsPerUnit, scmPreparedDonorRatio
        case trajectoryFeaturesPath, trajectoryFeaturesRows, trajectoryFeaturesCount
        case receptorGridPath, receptorGridMethodDone
        case receptorGridMatched, receptorGridCells
        case footprintPath, footprintTimes, footprintRegions
        case sourceInversionPath, sourceInversionContributionsPath
        case sourceInversionRollingPath
        case sourceInversionIntercept, sourceInversionAlpha
        case sourceInversionR2, sourceInversionRMSE, sourceInversionNObs
        case sourceInversionTop, sourceInversionTopShare
        case sourceInversionRegionsCount
        case hysplitFeaturesPath, hysplitFeaturesRows, hysplitFeaturesCount
        case hysplitSites, hysplitTdumps, gdasMissing, gdasKnown, gdasHave
        case benchmarkSeriesPath, benchmarkScoresPath
        case benchWMPath, benchWMSummaryPath, benchWMRows
        case benchWMFamiliesDone, benchWMMethodsDone, benchWMSweep, benchWMBest
        case chronosPDPPath, chronosPDPCurves, chronosPDPVariablesDone
        case chronosPDPRows, chronosPDPAnchorsUsed
        case attentionPath, attentionTimePath, attentionSummaryPath
        case attentionGroups, attentionTimeSeries, attentionTargetShare
        case attentionCovariateShare, attentionNLayers, attentionContextPatches
        case attentionOutputPatches, attentionAnchorUsed
        case embedVectorsPath, embedSilhouettePath, embedProjectionPath, embedSummaryPath
        case embedSites, embedDims, embedKScores, embedContextUsed
        case embedPoints, embedGroups, embedSilhouette
        case stationListPath, stationListRows, stationDataPath
        case stationDataRows, stationDataStations, stationDataPollutants
        case dateColumn, configPath
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 1
        panel = try c.decodeIfPresent(String.self, forKey: .panel)
        tablePath = try c.decodeIfPresent(String.self, forKey: .tablePath)
        sourcePath = try c.decodeIfPresent(String.self, forKey: .sourcePath)
        exclusionText = try c.decodeIfPresent(String.self, forKey: .exclusionText) ?? ""
        target = try c.decodeIfPresent(String.self, forKey: .target) ?? ""
        covariates = try c.decodeIfPresent([String].self, forKey: .covariates) ?? []
        timeVariables = try c.decodeIfPresent([String].self, forKey: .timeVariables) ?? []
        backend = try c.decodeIfPresent(String.self, forKey: .backend) ?? "lightgbm"
        lightgbm = try c.decodeIfPresent(LightGBMSettings.self, forKey: .lightgbm) ?? LightGBMSettings()
        flaml = try c.decodeIfPresent(FlamlSettings.self, forKey: .flaml) ?? FlamlSettings()
        split = try c.decodeIfPresent(SplitSettings.self, forKey: .split) ?? SplitSettings()
        samples = try c.decodeIfPresent(Int.self, forKey: .samples) ?? 100
        normaliseEngine =
            try c.decodeIfPresent(String.self, forKey: .normaliseEngine) ?? "standard"
        normaliseIntegration =
            try c.decodeIfPresent(String.self, forKey: .normaliseIntegration) ?? "auto"
        normaliseStrata = try c.decodeIfPresent(Int.self, forKey: .normaliseStrata) ?? 160
        crossfitFolds = try c.decodeIfPresent(Int.self, forKey: .crossfitFolds) ?? 5
        normaliseAuto = try c.decodeIfPresent(Bool.self, forKey: .normaliseAuto) ?? false
        normaliseConvergenceMetric =
            try c.decodeIfPresent(String.self, forKey: .normaliseConvergenceMetric) ?? "series"
        normaliseTolerance =
            try c.decodeIfPresent(String.self, forKey: .normaliseTolerance) ?? ""
        normaliseStreak = try c.decodeIfPresent(Int.self, forKey: .normaliseStreak) ?? 0
        normaliseBatchSize = try c.decodeIfPresent(Int.self, forKey: .normaliseBatchSize) ?? 100
        normaliseMaxSamples = try c.decodeIfPresent(Int.self, forKey: .normaliseMaxSamples) ?? 5000
        resampleOverrides =
            try c.decodeIfPresent([String: Bool].self, forKey: .resampleOverrides) ?? [:]
        poolSource = try c.decodeIfPresent(String.self, forKey: .poolSource) ?? "record"
        poolPath = try c.decodeIfPresent(String.self, forKey: .poolPath)
        oxO3Column = try c.decodeIfPresent(String.self, forKey: .oxO3Column) ?? ""
        oxNO2Column = try c.decodeIfPresent(String.self, forKey: .oxNO2Column) ?? ""
        oxNOColumn = try c.decodeIfPresent(String.self, forKey: .oxNOColumn) ?? ""
        oxUnit = try c.decodeIfPresent(String.self, forKey: .oxUnit) ?? "ug_m3"
        regimePrecursors =
            try c.decodeIfPresent([String].self, forKey: .regimePrecursors) ?? []
        pathThermalVars =
            try c.decodeIfPresent([String].self, forKey: .pathThermalVars) ?? []
        pathConditionalK = try c.decodeIfPresent(Int.self, forKey: .pathConditionalK) ?? 0
        pathLogTransform = try c.decodeIfPresent(Bool.self, forKey: .pathLogTransform) ?? true
        pathDecoupleDirectThermal =
            try c.decodeIfPresent(Bool.self, forKey: .pathDecoupleDirectThermal) ?? false
        pathHeatingBase = try c.decodeIfPresent(String.self, forKey: .pathHeatingBase) ?? ""
        tracerColumn = try c.decodeIfPresent(String.self, forKey: .tracerColumn) ?? ""
        tracerBgMode = try c.decodeIfPresent(String.self, forKey: .tracerBgMode) ?? "quantile"
        simexNoisyVar = try c.decodeIfPresent(String.self, forKey: .simexNoisyVar) ?? ""
        simexNoiseSD = try c.decodeIfPresent(Double.self, forKey: .simexNoiseSD) ?? 0.35
        simexNoiseMode =
            try c.decodeIfPresent(String.self, forKey: .simexNoiseMode) ?? "multiplicative"
        simexExtrap = try c.decodeIfPresent(String.self, forKey: .simexExtrap) ?? "quadratic"
        simexReplicates = try c.decodeIfPresent(Int.self, forKey: .simexReplicates) ?? 8
        simexErrorAutocorr = try c.decodeIfPresent(Double.self, forKey: .simexErrorAutocorr) ?? 0.0
        decomposeMethod = try c.decodeIfPresent(String.self, forKey: .decomposeMethod) ?? "emission"
        decomposeAttribution =
            try c.decodeIfPresent(String.self, forKey: .decomposeAttribution) ?? "auto"
        decomposeGroups = try c.decodeIfPresent(String.self, forKey: .decomposeGroups) ?? ""
        decomposeInteractions =
            try c.decodeIfPresent(Bool.self, forKey: .decomposeInteractions) ?? false
        decomposeEngine = try c.decodeIfPresent(String.self, forKey: .decomposeEngine) ?? "automl"
        decomposeEstimate = try c.decodeIfPresent(String.self, forKey: .decomposeEstimate) ?? "level"
        chronosMode = try c.decodeIfPresent(String.self, forKey: .chronosMode) ?? "deweather"
        chronosEstimate = try c.decodeIfPresent(String.self, forKey: .chronosEstimate) ?? "level"
        chronosLogTransform =
            try c.decodeIfPresent(Bool.self, forKey: .chronosLogTransform) ?? false
        chronosPairing = try c.decodeIfPresent(String.self, forKey: .chronosPairing) ?? "auto"
        chronosPointEstimate =
            try c.decodeIfPresent(String.self, forKey: .chronosPointEstimate) ?? "median"
        chronosDebiasResidual =
            try c.decodeIfPresent(Bool.self, forKey: .chronosDebiasResidual) ?? false
        chronosGateSurprise =
            try c.decodeIfPresent(Bool.self, forKey: .chronosGateSurprise) ?? false
        chronosSurpriseTau =
            try c.decodeIfPresent(Double.self, forKey: .chronosSurpriseTau) ?? 1.0
        chronosDraws = try c.decodeIfPresent(Int.self, forKey: .chronosDraws) ?? 8
        chronosDevice = try c.decodeIfPresent(String.self, forKey: .chronosDevice) ?? "auto"
        chronosModelPath = try c.decodeIfPresent(String.self, forKey: .chronosModelPath)
        finetuneMode = try c.decodeIfPresent(String.self, forKey: .finetuneMode) ?? "lora"
        finetuneSteps = try c.decodeIfPresent(Int.self, forKey: .finetuneSteps) ?? 1000
        finetuneOutput = try c.decodeIfPresent(String.self, forKey: .finetuneOutput)
        saveEstimatorOutput = try c.decodeIfPresent(String.self, forKey: .saveEstimatorOutput)
        imputeColumn = try c.decodeIfPresent(String.self, forKey: .imputeColumn) ?? ""
        imputeDirection =
            try c.decodeIfPresent(String.self, forKey: .imputeDirection) ?? "bidirectional"
        imputeMaxGap = try c.decodeIfPresent(Int.self, forKey: .imputeMaxGap) ?? 0
        imputeUseMet = try c.decodeIfPresent(Bool.self, forKey: .imputeUseMet) ?? true
        screenMaxValue = try c.decodeIfPresent(Double.self, forKey: .screenMaxValue) ?? 0.0
        screenFlatline = try c.decodeIfPresent(Int.self, forKey: .screenFlatline) ?? 6
        screenIQRRule = try c.decodeIfPresent(Double.self, forKey: .screenIQRRule) ?? 0.0
        screenMetBounds = try c.decodeIfPresent(Bool.self, forKey: .screenMetBounds) ?? true
        screenGroup = try c.decodeIfPresent(String.self, forKey: .screenGroup) ?? ""
        screenNegative = try c.decodeIfPresent(String.self, forKey: .screenNegative) ?? "nan"
        lagDriver = try c.decodeIfPresent(String.self, forKey: .lagDriver) ?? ""
        lagMaxLag = try c.decodeIfPresent(Int.self, forKey: .lagMaxLag) ?? 48
        lagPrewhiten = try c.decodeIfPresent(Bool.self, forKey: .lagPrewhiten) ?? true
        figureKind = try c.decodeIfPresent(String.self, forKey: .figureKind) ?? "normalise"
        figurePreset = try c.decodeIfPresent(String.self, forKey: .figurePreset) ?? "elsevier"
        figureWidth = try c.decodeIfPresent(Double.self, forKey: .figureWidth) ?? 0.0
        figureHeight = try c.decodeIfPresent(Double.self, forKey: .figureHeight) ?? 0.0
        figureFormat = try c.decodeIfPresent(String.self, forKey: .figureFormat) ?? "pdf"
        rollingWindowDays = try c.decodeIfPresent(Int.self, forKey: .rollingWindowDays) ?? 14
        rollingStepDays = try c.decodeIfPresent(Int.self, forKey: .rollingStepDays) ?? 7
        multiscaleFastDays = try c.decodeIfPresent(Int.self, forKey: .multiscaleFastDays) ?? 14
        multiscaleMesoDays = try c.decodeIfPresent(Int.self, forKey: .multiscaleMesoDays) ?? 90
        multiscaleSlowDays = try c.decodeIfPresent(Int.self, forKey: .multiscaleSlowDays) ?? 365
        multiscaleSamples = try c.decodeIfPresent(Int.self, forKey: .multiscaleSamples) ?? 100
        benchFamily = try c.decodeIfPresent(String.self, forKey: .benchFamily) ?? "F1_additive"
        benchDays = try c.decodeIfPresent(Int.self, forKey: .benchDays) ?? 180
        networkPanelPath = try c.decodeIfPresent(String.self, forKey: .networkPanelPath)
        networkDateCol = try c.decodeIfPresent(String.self, forKey: .networkDateCol) ?? ""
        networkUnitCol = try c.decodeIfPresent(String.self, forKey: .networkUnitCol) ?? ""
        networkValueCol = try c.decodeIfPresent(String.self, forKey: .networkValueCol) ?? ""
        networkSamples = try c.decodeIfPresent(Int.self, forKey: .networkSamples) ?? 60
        embedContextLength =
            try c.decodeIfPresent(Int.self, forKey: .embedContextLength) ?? 0
        embedGroupCol = try c.decodeIfPresent(String.self, forKey: .embedGroupCol) ?? ""
        embedKMin = try c.decodeIfPresent(Int.self, forKey: .embedKMin) ?? 2
        embedKMax = try c.decodeIfPresent(Int.self, forKey: .embedKMax) ?? 11
        embedMetric = try c.decodeIfPresent(String.self, forKey: .embedMetric) ?? "euclidean"
        embedProjection =
            try c.decodeIfPresent(String.self, forKey: .embedProjection) ?? "pca"
        embedSeed = try c.decodeIfPresent(Int.self, forKey: .embedSeed) ?? 0
        panelPath = try c.decodeIfPresent(String.self, forKey: .panelPath)
        treatedUnit = try c.decodeIfPresent(String.self, forKey: .treatedUnit) ?? ""
        cutoff = try c.decodeIfPresent(String.self, forKey: .cutoff) ?? ""
        footprintSpecs = try c.decodeIfPresent(String.self, forKey: .footprintSpecs) ?? ""
        transportSeries = try c.decodeIfPresent(String.self, forKey: .transportSeries)
        metHead = try c.decodeIfPresent(String.self, forKey: .metHead) ?? "gam"
        cvFolds = try c.decodeIfPresent(Int.self, forKey: .cvFolds) ?? 5
        cvGap = try c.decodeIfPresent(Int.self, forKey: .cvGap) ?? 0
        polarValue = try c.decodeIfPresent(String.self, forKey: .polarValue) ?? "value"
        polarStatistic = try c.decodeIfPresent(String.self, forKey: .polarStatistic) ?? "mean"
        polarWindDirection =
            try c.decodeIfPresent(String.self, forKey: .polarWindDirection) ?? "wd"
        polarWindSpeed = try c.decodeIfPresent(String.self, forKey: .polarWindSpeed) ?? "ws"
        metSite = try c.decodeIfPresent(String.self, forKey: .metSite) ?? ""
        metLat = try c.decodeIfPresent(String.self, forKey: .metLat) ?? ""
        metLon = try c.decodeIfPresent(String.self, forKey: .metLon) ?? ""
        metFrom = try c.decodeIfPresent(String.self, forKey: .metFrom) ?? "2020-01-01"
        metTo = try c.decodeIfPresent(String.self, forKey: .metTo) ?? "2020-12-31"
        stationProvider = try c.decodeIfPresent(String.self, forKey: .stationProvider) ?? "uk"
        stationSource = try c.decodeIfPresent(String.self, forKey: .stationSource) ?? "aurn"
        stationCountry = try c.decodeIfPresent(String.self, forKey: .stationCountry) ?? ""
        stationKey = try c.decodeIfPresent(String.self, forKey: .stationKey) ?? ""
        stationPollutants =
            try c.decodeIfPresent(String.self, forKey: .stationPollutants) ?? "PM2.5, NO2, O3"
        stationCodes = try c.decodeIfPresent(String.self, forKey: .stationCodes) ?? ""
        stationFrom = try c.decodeIfPresent(String.self, forKey: .stationFrom) ?? ""
        stationTo = try c.decodeIfPresent(String.self, forKey: .stationTo) ?? ""
        stationMet = try c.decodeIfPresent(String.self, forKey: .stationMet) ?? "openmeteo"
        runArchive = try c.decodeIfPresent(String.self, forKey: .runArchive)
        cycleColumn = try c.decodeIfPresent(String.self, forKey: .cycleColumn) ?? ""
        reportRun = try c.decodeIfPresent(String.self, forKey: .reportRun)
        assistantProviderId =
            try c.decodeIfPresent(String.self, forKey: .assistantProviderId) ?? ""
        assistantModel = try c.decodeIfPresent(String.self, forKey: .assistantModel) ?? ""
        assistantEffort = try c.decodeIfPresent(String.self, forKey: .assistantEffort) ?? "auto"
        assistantKey = try c.decodeIfPresent(String.self, forKey: .assistantKey) ?? ""
        assistantBaseURL =
            try c.decodeIfPresent(String.self, forKey: .assistantBaseURL) ?? ""
        language = try c.decodeIfPresent(String.self, forKey: .language) ?? "en"
        enginePath = try c.decodeIfPresent(String.self, forKey: .enginePath) ?? ""
        backtestHorizon = try c.decodeIfPresent(Int.self, forKey: .backtestHorizon) ?? 0
        backtestStride = try c.decodeIfPresent(Int.self, forKey: .backtestStride) ?? 0
        backtestCalibrate =
            try c.decodeIfPresent(Bool.self, forKey: .backtestCalibrate) ?? false
        backtestCalibrationFrac =
            try c.decodeIfPresent(Double.self, forKey: .backtestCalibrationFrac) ?? 0.5
        clusterTdumps = try c.decodeIfPresent(String.self, forKey: .clusterTdumps) ?? ""
        clusterMetric = try c.decodeIfPresent(String.self, forKey: .clusterMetric) ?? "euclidean"
        clusterUseRust = try c.decodeIfPresent(Bool.self, forKey: .clusterUseRust) ?? false
        clusterCount = try c.decodeIfPresent(Int.self, forKey: .clusterCount) ?? 0
        clusterMinHours = try c.decodeIfPresent(Int.self, forKey: .clusterMinHours) ?? 0
        clusterSummarise = try c.decodeIfPresent(Bool.self, forKey: .clusterSummarise) ?? true
        seriesColumn = try c.decodeIfPresent(String.self, forKey: .seriesColumn) ?? "normalised"
        trendSeasonal = try c.decodeIfPresent(String.self, forKey: .trendSeasonal) ?? "auto"
        trendSegments = try c.decodeIfPresent(Int.self, forKey: .trendSegments) ?? 1
        trendBootstrap = try c.decodeIfPresent(Int.self, forKey: .trendBootstrap) ?? 1000
        trendAggregate = try c.decodeIfPresent(String.self, forKey: .trendAggregate) ?? "none"
        trendScheme = try c.decodeIfPresent(String.self, forKey: .trendScheme) ?? "moving"
        trendEstimator = try c.decodeIfPresent(String.self, forKey: .trendEstimator) ?? "ols"
        trendBlock = try c.decodeIfPresent(Int.self, forKey: .trendBlock) ?? 0
        trendSeed = try c.decodeIfPresent(Int.self, forKey: .trendSeed) ?? 0
        eventsMethod = try c.decodeIfPresent(String.self, forKey: .eventsMethod) ?? "iqr"
        eventsK = try c.decodeIfPresent(Double.self, forKey: .eventsK) ?? 3.0
        eventsAlpha = try c.decodeIfPresent(Double.self, forKey: .eventsAlpha) ?? 0.01
        eventsMinLength = try c.decodeIfPresent(Int.self, forKey: .eventsMinLength) ?? 3
        eventsDirection = try c.decodeIfPresent(String.self, forKey: .eventsDirection) ?? "both"
        normalisedPath = try c.decodeIfPresent(String.self, forKey: .normalisedPath)
        latestRun = try c.decodeIfPresent(String.self, forKey: .latestRun)
        latestResultRun = try c.decodeIfPresent(String.self, forKey: .latestResultRun)
        runStatisticsPath = try c.decodeIfPresent(String.self, forKey: .runStatisticsPath)
        decompositionPath = try c.decodeIfPresent(String.self, forKey: .decompositionPath)
        decompositionInteractionsPath = try c.decodeIfPresent(
            String.self, forKey: .decompositionInteractionsPath)
        eventsPath = try c.decodeIfPresent(String.self, forKey: .eventsPath)
        eventScorePath = try c.decodeIfPresent(String.self, forKey: .eventScorePath)
        reportPath = try c.decodeIfPresent(String.self, forKey: .reportPath)
        screenMinValue = try c.decodeIfPresent(Double.self, forKey: .screenMinValue) ?? 0.0
        screenBounds = try c.decodeIfPresent(String.self, forKey: .screenBounds) ?? ""
        lagMaxAR = try c.decodeIfPresent(Int.self, forKey: .lagMaxAR) ?? 24
        lagAlpha = try c.decodeIfPresent(Double.self, forKey: .lagAlpha) ?? 0.05
        lagFreq = try c.decodeIfPresent(String.self, forKey: .lagFreq) ?? ""
        imputeQuantiles = try c.decodeIfPresent(String.self, forKey: .imputeQuantiles) ?? ""
        imputeCalibrate = try c.decodeIfPresent(Bool.self, forKey: .imputeCalibrate) ?? false
        chronosContextLength = try c.decodeIfPresent(Int.self, forKey: .chronosContextLength) ?? 0
        chronosPredictionLength = try c.decodeIfPresent(Int.self, forKey: .chronosPredictionLength) ?? 0
        chronosQuantiles = try c.decodeIfPresent(String.self, forKey: .chronosQuantiles) ?? ""
        chronosSaveBank = try c.decodeIfPresent(Bool.self, forKey: .chronosSaveBank) ?? false
        chronosBankPath = try c.decodeIfPresent(String.self, forKey: .chronosBankPath)
        finetuneBatchSize = try c.decodeIfPresent(Int.self, forKey: .finetuneBatchSize) ?? 0
        finetuneLearningRate = try c.decodeIfPresent(Double.self, forKey: .finetuneLearningRate) ?? 0.0
        backtestPredictions = try c.decodeIfPresent(Bool.self, forKey: .backtestPredictions) ?? false
        figureDPI = try c.decodeIfPresent(Int.self, forKey: .figureDPI) ?? 0
        figureTitle = try c.decodeIfPresent(String.self, forKey: .figureTitle) ?? ""
        figureShowTSV = try c.decodeIfPresent(Bool.self, forKey: .figureShowTSV) ?? false
        figureShapleyMean = try c.decodeIfPresent(Bool.self, forKey: .figureShapleyMean) ?? false
        figurePanelLetters = try c.decodeIfPresent(Bool.self, forKey: .figurePanelLetters) ?? false
        figurePanelStyle = try c.decodeIfPresent(String.self, forKey: .figurePanelStyle) ?? "a"
        figurePanelBold = try c.decodeIfPresent(Bool.self, forKey: .figurePanelBold) ?? true
        figurePanelStart = try c.decodeIfPresent(String.self, forKey: .figurePanelStart) ?? "a"
        figureFormulas = try c.decodeIfPresent(Bool.self, forKey: .figureFormulas) ?? true
        figureLegendLoc = try c.decodeIfPresent(String.self, forKey: .figureLegendLoc) ?? ""
        figureLegendColumns = try c.decodeIfPresent(Int.self, forKey: .figureLegendColumns) ?? 0
        figureLegendSize = try c.decodeIfPresent(Double.self, forKey: .figureLegendSize) ?? 0.0
        figureLegendFrame = try c.decodeIfPresent(String.self, forKey: .figureLegendFrame) ?? "keep"
        figureLineWidth = try c.decodeIfPresent(Double.self, forKey: .figureLineWidth) ?? 0.0
        figureMarkerSize = try c.decodeIfPresent(Double.self, forKey: .figureMarkerSize) ?? 0.0
        figureTickSize = try c.decodeIfPresent(Double.self, forKey: .figureTickSize) ?? 0.0
        figureTickRotation = try c.decodeIfPresent(String.self, forKey: .figureTickRotation) ?? ""
        figureColorbarLoc = try c.decodeIfPresent(String.self, forKey: .figureColorbarLoc) ?? ""
        figureColorbarWidth = try c.decodeIfPresent(Double.self, forKey: .figureColorbarWidth) ?? 0.0
        figureColorbarHeight =
            try c.decodeIfPresent(Double.self, forKey: .figureColorbarHeight) ?? 0.0
        networkFactors = try c.decodeIfPresent(Int.self, forKey: .networkFactors) ?? 1
        worldTargets = try c.decodeIfPresent(String.self, forKey: .worldTargets) ?? ""
        worldModelBackend = try c.decodeIfPresent(String.self, forKey: .worldModelBackend) ?? "separable"
        worldModelSamples = try c.decodeIfPresent(Int.self, forKey: .worldModelSamples) ?? 0
        worldModelMethod = try c.decodeIfPresent(String.self, forKey: .worldModelMethod) ?? "auto"
        worldModelInteractions = try c.decodeIfPresent(Bool.self, forKey: .worldModelInteractions) ?? false
        worldModelUnpaired = try c.decodeIfPresent(Bool.self, forKey: .worldModelUnpaired) ?? false
        worldModelBackground =
            try c.decodeIfPresent(String.self, forKey: .worldModelBackground) ?? "none"
        worldModelSeed = try c.decodeIfPresent(Int.self, forKey: .worldModelSeed) ?? 0
        worldRolloutStart =
            try c.decodeIfPresent(String.self, forKey: .worldRolloutStart) ?? ""
        worldRolloutEnd = try c.decodeIfPresent(String.self, forKey: .worldRolloutEnd) ?? ""
        worldRolloutScenario =
            try c.decodeIfPresent(String.self, forKey: .worldRolloutScenario) ?? ""
        worldRolloutScale =
            try c.decodeIfPresent(Double.self, forKey: .worldRolloutScale) ?? 1.0
        worldRolloutShifts =
            try c.decodeIfPresent(String.self, forKey: .worldRolloutShifts) ?? ""
        worldRolloutSpeciesScale =
            try c.decodeIfPresent(String.self, forKey: .worldRolloutSpeciesScale) ?? ""
        worldRolloutBoots =
            try c.decodeIfPresent(Int.self, forKey: .worldRolloutBoots) ?? 0
        worldRolloutBlockHours =
            try c.decodeIfPresent(Int.self, forKey: .worldRolloutBlockHours) ?? 24
        worldRolloutCarryover =
            try c.decodeIfPresent(Bool.self, forKey: .worldRolloutCarryover) ?? true
        chemCutoffDays = try c.decodeIfPresent(Double.self, forKey: .chemCutoffDays) ?? 0.0
        chemSplits = try c.decodeIfPresent(Int.self, forKey: .chemSplits) ?? 0
        chemLogTransform = try c.decodeIfPresent(Bool.self, forKey: .chemLogTransform) ?? false
        chemUnpaired = try c.decodeIfPresent(Bool.self, forKey: .chemUnpaired) ?? false
        chemWritePairs = try c.decodeIfPresent(Bool.self, forKey: .chemWritePairs) ?? false
        eventsAdaptive = try c.decodeIfPresent(Bool.self, forKey: .eventsAdaptive) ?? false
        eventsContextLength = try c.decodeIfPresent(Int.self, forKey: .eventsContextLength) ?? 0
        eventsPredictionLength = try c.decodeIfPresent(Int.self, forKey: .eventsPredictionLength) ?? 0
        normaliseControlVariates = try c.decodeIfPresent(Bool.self, forKey: .normaliseControlVariates) ?? false
        normaliseBlockMode = try c.decodeIfPresent(String.self, forKey: .normaliseBlockMode) ?? "independent"
        normaliseBlockHours = try c.decodeIfPresent(Int.self, forKey: .normaliseBlockHours) ?? 0
        normaliseDMLCutoffDays = try c.decodeIfPresent(Double.self, forKey: .normaliseDMLCutoffDays) ?? 0.0
        normaliseDMLHarmonics = try c.decodeIfPresent(Int.self, forKey: .normaliseDMLHarmonics) ?? 0
        decomposePermutations = try c.decodeIfPresent(Int.self, forKey: .decomposePermutations) ?? 0
        rollingSamples = try c.decodeIfPresent(Int.self, forKey: .rollingSamples) ?? 100
        pdpVariables = try c.decodeIfPresent(String.self, forKey: .pdpVariables) ?? ""
        pdpGridPoints = try c.decodeIfPresent(Int.self, forKey: .pdpGridPoints) ?? 50
        pdpKind = try c.decodeIfPresent(String.self, forKey: .pdpKind) ?? "pdp"
        pdpBins = try c.decodeIfPresent(Int.self, forKey: .pdpBins) ?? 20
        chronosPDPVars = try c.decodeIfPresent(String.self, forKey: .chronosPDPVars) ?? ""
        chronosPDPAnchors =
            try c.decodeIfPresent(Int.self, forKey: .chronosPDPAnchors) ?? 8
        chronosPDPGrid = try c.decodeIfPresent(Int.self, forKey: .chronosPDPGrid) ?? 25
        chronosPDPHorizon =
            try c.decodeIfPresent(Int.self, forKey: .chronosPDPHorizon) ?? 0
        chronosPDPRange =
            try c.decodeIfPresent(String.self, forKey: .chronosPDPRange) ?? "0.01,0.99"
        chronosPDPPastOnly =
            try c.decodeIfPresent(String.self, forKey: .chronosPDPPastOnly) ?? ""
        attentionAnchor = try c.decodeIfPresent(String.self, forKey: .attentionAnchor) ?? ""
        attentionHorizon = try c.decodeIfPresent(Int.self, forKey: .attentionHorizon) ?? 0
        attentionPastOnly =
            try c.decodeIfPresent(String.self, forKey: .attentionPastOnly) ?? ""
        attentionLayers =
            try c.decodeIfPresent(String.self, forKey: .attentionLayers) ?? "all"
        uncertaintyModels = try c.decodeIfPresent(Int.self, forKey: .uncertaintyModels) ?? 5
        uncertaintyBackend = try c.decodeIfPresent(String.self, forKey: .uncertaintyBackend) ?? "lightgbm"
        uncertaintyResample = try c.decodeIfPresent(String.self, forKey: .uncertaintyResample) ?? ""
        uncertaintySeed = try c.decodeIfPresent(Int.self, forKey: .uncertaintySeed) ?? 0
        uncertaintyCores = try c.decodeIfPresent(Int.self, forKey: .uncertaintyCores) ?? 0
        uncertaintyModelConfig =
            try c.decodeIfPresent(String.self, forKey: .uncertaintyModelConfig) ?? ""
        benchLambda = try c.decodeIfPresent(Double.self, forKey: .benchLambda) ?? 0.5
        benchFloorQuantile = try c.decodeIfPresent(Double.self, forKey: .benchFloorQuantile) ?? 0.0
        benchSeed = try c.decodeIfPresent(Int.self, forKey: .benchSeed) ?? 0
        benchEventStartDay = try c.decodeIfPresent(Int.self, forKey: .benchEventStartDay) ?? 0
        benchEventDurationDays = try c.decodeIfPresent(Int.self, forKey: .benchEventDurationDays) ?? 0
        benchEventReductionPct = try c.decodeIfPresent(Double.self, forKey: .benchEventReductionPct) ?? 0.0
        benchTrendPct = try c.decodeIfPresent(Double.self, forKey: .benchTrendPct) ?? 0.0
        benchNoiseSD = try c.decodeIfPresent(Double.self, forKey: .benchNoiseSD) ?? 0.0
        benchShuffle = try c.decodeIfPresent(Bool.self, forKey: .benchShuffle) ?? true
        benchWMKind = try c.decodeIfPresent(String.self, forKey: .benchWMKind) ?? "families"
        benchWMFamilies =
            try c.decodeIfPresent(String.self, forKey: .benchWMFamilies)
            ?? "F1_additive, F2_multiplicative, F3_titration, F4_nonstationary, F5_transport, F6_interaction_dial"
        benchWMLambdas =
            try c.decodeIfPresent(String.self, forKey: .benchWMLambdas)
            ?? "0, 0.25, 0.5, 0.75, 1"
        benchWMMethods =
            try c.decodeIfPresent(String.self, forKey: .benchWMMethods)
            ?? "raw_linear, log1p_linear, separable_wm"
        benchWMDays = try c.decodeIfPresent(Int.self, forKey: .benchWMDays) ?? 45
        benchWMSamples = try c.decodeIfPresent(Int.self, forKey: .benchWMSamples) ?? 80
        benchWMNoise = try c.decodeIfPresent(Double.self, forKey: .benchWMNoise) ?? 1.2
        benchWMSeed = try c.decodeIfPresent(Int.self, forKey: .benchWMSeed) ?? 0
        reportTitle = try c.decodeIfPresent(String.self, forKey: .reportTitle) ?? ""
        reportFormat = try c.decodeIfPresent(String.self, forKey: .reportFormat) ?? "html"
        reportEmbedFigure =
            try c.decodeIfPresent(Bool.self, forKey: .reportEmbedFigure) ?? false
        scmBackend = try c.decodeIfPresent(String.self, forKey: .scmBackend) ?? "ascm"
        scmDonors = try c.decodeIfPresent(String.self, forKey: .scmDonors) ?? ""
        scmDateCol = try c.decodeIfPresent(String.self, forKey: .scmDateCol) ?? ""
        scmUnitCol = try c.decodeIfPresent(String.self, forKey: .scmUnitCol) ?? ""
        scmOutcomeCol = try c.decodeIfPresent(String.self, forKey: .scmOutcomeCol) ?? ""
        scmCovariates = try c.decodeIfPresent(String.self, forKey: .scmCovariates) ?? ""
        scmResampleVars = try c.decodeIfPresent(String.self, forKey: .scmResampleVars) ?? ""
        scmDeweatherMethod = try c.decodeIfPresent(String.self, forKey: .scmDeweatherMethod) ?? "dml"
        scmSpilloverColumn = try c.decodeIfPresent(String.self, forKey: .scmSpilloverColumn) ?? ""
        invertDateCol = try c.decodeIfPresent(String.self, forKey: .invertDateCol) ?? ""
        invertUnitCol = try c.decodeIfPresent(String.self, forKey: .invertUnitCol) ?? ""
        invertValueCol = try c.decodeIfPresent(String.self, forKey: .invertValueCol) ?? ""
        invertRegionCols = try c.decodeIfPresent(String.self, forKey: .invertRegionCols) ?? ""
        invertSpatialAlpha = try c.decodeIfPresent(Double.self, forKey: .invertSpatialAlpha) ?? 0.0
        invertSpatialScaleKm = try c.decodeIfPresent(Double.self, forKey: .invertSpatialScaleKm) ?? 0.0
        invertBootstraps = try c.decodeIfPresent(Int.self, forKey: .invertBootstraps) ?? 0
        invertSeed = try c.decodeIfPresent(Int.self, forKey: .invertSeed) ?? 0
        clusterSite = try c.decodeIfPresent(String.self, forKey: .clusterSite) ?? ""
        clusterMaxClusters = try c.decodeIfPresent(Int.self, forKey: .clusterMaxClusters) ?? 0
        clusterPoints = try c.decodeIfPresent(Int.self, forKey: .clusterPoints) ?? 0
        clusterZScale = try c.decodeIfPresent(Double.self, forKey: .clusterZScale) ?? 0.0
        clusterTolerance = try c.decodeIfPresent(String.self, forKey: .clusterTolerance) ?? ""
        clusterDateCol = try c.decodeIfPresent(String.self, forKey: .clusterDateCol) ?? ""
        separabilityNonlinear = try c.decodeIfPresent(Bool.self, forKey: .separabilityNonlinear) ?? true
        separabilitySeed = try c.decodeIfPresent(Int.self, forKey: .separabilitySeed) ?? 0
        metFeatureGroup = try c.decodeIfPresent(String.self, forKey: .metFeatureGroup) ?? ""
        metFeatureTau = try c.decodeIfPresent(Double.self, forKey: .metFeatureTau) ?? 12.0
        metFeatureTempUnit = try c.decodeIfPresent(String.self, forKey: .metFeatureTempUnit) ?? "auto"
        rollingCores = try c.decodeIfPresent(Int.self, forKey: .rollingCores) ?? 0
        benchStartDate = try c.decodeIfPresent(String.self, forKey: .benchStartDate) ?? ""
        benchFrequency = try c.decodeIfPresent(String.self, forKey: .benchFrequency) ?? "h"
        scmPlaceboPlace = try c.decodeIfPresent(String.self, forKey: .scmPlaceboPlace) ?? "space"
        scmPlaceboEvery = try c.decodeIfPresent(Int.self, forKey: .scmPlaceboEvery) ?? 7
        scmPlaceboPath = try c.decodeIfPresent(String.self, forKey: .scmPlaceboPath)
        scmLatCol = try c.decodeIfPresent(String.self, forKey: .scmLatCol) ?? ""
        scmLonCol = try c.decodeIfPresent(String.self, forKey: .scmLonCol) ?? ""
        scmConformalPerm = try c.decodeIfPresent(Int.self, forKey: .scmConformalPerm) ?? 1000
        scmPretrendAlpha = try c.decodeIfPresent(Double.self, forKey: .scmPretrendAlpha) ?? 0.05
        scmUncertaintyMethod =
            try c.decodeIfPresent(String.self, forKey: .scmUncertaintyMethod) ?? "jackknife"
        scmUncertaintyB = try c.decodeIfPresent(Int.self, forKey: .scmUncertaintyB) ?? 200
        scmSimilarityKeep = try c.decodeIfPresent(Int.self, forKey: .scmSimilarityKeep) ?? 10
        scmSimilarityMethod =
            try c.decodeIfPresent(String.self, forKey: .scmSimilarityMethod) ?? "embedding"
        scmDonutRadii =
            try c.decodeIfPresent(String.self, forKey: .scmDonutRadii) ?? "0,25,50,100"
        scmDonutMinDonors =
            try c.decodeIfPresent(Int.self, forKey: .scmDonutMinDonors) ?? 3
        scmScreenMinKm = try c.decodeIfPresent(String.self, forKey: .scmScreenMinKm) ?? ""
        scmScreenMaxKm = try c.decodeIfPresent(String.self, forKey: .scmScreenMaxKm) ?? ""
        scmScreenSectors = try c.decodeIfPresent(String.self, forKey: .scmScreenSectors) ?? ""
        scmScreenNSectors = try c.decodeIfPresent(Int.self, forKey: .scmScreenNSectors) ?? 8
        scmPrepareMinCoverage =
            try c.decodeIfPresent(Double.self, forKey: .scmPrepareMinCoverage) ?? 0.65
        scmPrepareFreq = try c.decodeIfPresent(String.self, forKey: .scmPrepareFreq) ?? "D"
        scmHonestMethod =
            try c.decodeIfPresent(String.self, forKey: .scmHonestMethod) ?? "relative_magnitude"
        scmHonestCI = try c.decodeIfPresent(Double.self, forKey: .scmHonestCI) ?? 0.95
        scmHonestHorizon = try c.decodeIfPresent(Int.self, forKey: .scmHonestHorizon) ?? 0
        scmHonestGrid = try c.decodeIfPresent(String.self, forKey: .scmHonestGrid) ?? ""
        scmStaggeredTreated =
            try c.decodeIfPresent(String.self, forKey: .scmStaggeredTreated) ?? ""
        scmStaggeredCutoffs =
            try c.decodeIfPresent(String.self, forKey: .scmStaggeredCutoffs) ?? ""
        scmStaggeredIncludeNYT =
            try c.decodeIfPresent(Bool.self, forKey: .scmStaggeredIncludeNYT) ?? false
        scmStaggeredHorizon =
            try c.decodeIfPresent(Int.self, forKey: .scmStaggeredHorizon) ?? 0
        scmStaggeredBackend =
            try c.decodeIfPresent(String.self, forKey: .scmStaggeredBackend) ?? "scm"
        scmMLBackend = try c.decodeIfPresent(String.self, forKey: .scmMLBackend) ?? "flaml"
        scmMLBudget = try c.decodeIfPresent(Int.self, forKey: .scmMLBudget) ?? 0
        scmBayesDraws = try c.decodeIfPresent(Int.self, forKey: .scmBayesDraws) ?? 1000
        scmPlaceboMinPre = try c.decodeIfPresent(Int.self, forKey: .scmPlaceboMinPre) ?? 30
        scmConformalRefit = try c.decodeIfPresent(Bool.self, forKey: .scmConformalRefit) ?? false
        trajPrefix = try c.decodeIfPresent(String.self, forKey: .trajPrefix) ?? "traj_"
        trajPhysics = try c.decodeIfPresent(Bool.self, forKey: .trajPhysics) ?? true
        trajMinHours = try c.decodeIfPresent(Int.self, forKey: .trajMinHours) ?? 0
        trajRegionFile = try c.decodeIfPresent(String.self, forKey: .trajRegionFile)
        trajRegionFiles = try c.decodeIfPresent(String.self, forKey: .trajRegionFiles) ?? ""
        footprintBLHCoupled =
            try c.decodeIfPresent(Bool.self, forKey: .footprintBLHCoupled) ?? true
        footprintDecayHours =
            try c.decodeIfPresent(String.self, forKey: .footprintDecayHours) ?? ""
        footprintScavenging =
            try c.decodeIfPresent(String.self, forKey: .footprintScavenging) ?? ""
        physicsBLHFactor =
            try c.decodeIfPresent(String.self, forKey: .physicsBLHFactor) ?? ""
        physicsMinBLH = try c.decodeIfPresent(String.self, forKey: .physicsMinBLH) ?? ""
        physicsFallbackOn =
            try c.decodeIfPresent(Bool.self, forKey: .physicsFallbackOn) ?? true
        physicsFallbackHeight =
            try c.decodeIfPresent(Double.self, forKey: .physicsFallbackHeight) ?? 1500.0
        physicsHorizons =
            try c.decodeIfPresent(Bool.self, forKey: .physicsHorizons) ?? false
        receptorSeries = try c.decodeIfPresent(String.self, forKey: .receptorSeries)
        receptorValueCol = try c.decodeIfPresent(String.self, forKey: .receptorValueCol) ?? "value"
        receptorMethod = try c.decodeIfPresent(String.self, forKey: .receptorMethod) ?? "wcwt"
        receptorGridRes = try c.decodeIfPresent(Double.self, forKey: .receptorGridRes) ?? 0.5
        receptorMinCount = try c.decodeIfPresent(Int.self, forKey: .receptorMinCount) ?? 1
        inversionMatrix = try c.decodeIfPresent(String.self, forKey: .inversionMatrix)
        inversionSeries = try c.decodeIfPresent(String.self, forKey: .inversionSeries)
        inversionValueCol =
            try c.decodeIfPresent(String.self, forKey: .inversionValueCol) ?? ""
        inversionAlpha = try c.decodeIfPresent(String.self, forKey: .inversionAlpha) ?? ""
        inversionNonNegative =
            try c.decodeIfPresent(Bool.self, forKey: .inversionNonNegative) ?? true
        inversionBootstraps =
            try c.decodeIfPresent(Int.self, forKey: .inversionBootstraps) ?? 0
        inversionSeed = try c.decodeIfPresent(Int.self, forKey: .inversionSeed) ?? 0
        inversionWindowDays =
            try c.decodeIfPresent(String.self, forKey: .inversionWindowDays) ?? ""
        inversionStepDays =
            try c.decodeIfPresent(String.self, forKey: .inversionStepDays) ?? ""
        hysplitExec = try c.decodeIfPresent(String.self, forKey: .hysplitExec)
        hysplitMetDir = try c.decodeIfPresent(String.self, forKey: .hysplitMetDir)
        hysplitWorkDir = try c.decodeIfPresent(String.self, forKey: .hysplitWorkDir)
        hysplitFrom = try c.decodeIfPresent(String.self, forKey: .hysplitFrom) ?? ""
        hysplitTo = try c.decodeIfPresent(String.self, forKey: .hysplitTo) ?? ""
        hysplitStepH = try c.decodeIfPresent(Int.self, forKey: .hysplitStepH) ?? 6
        hysplitLat = try c.decodeIfPresent(String.self, forKey: .hysplitLat) ?? ""
        hysplitLon = try c.decodeIfPresent(String.self, forKey: .hysplitLon) ?? ""
        hysplitHeight = try c.decodeIfPresent(Double.self, forKey: .hysplitHeight) ?? 500.0
        hysplitHoursBack = try c.decodeIfPresent(Int.self, forKey: .hysplitHoursBack) ?? 72
        hysplitWorkers = try c.decodeIfPresent(Int.self, forKey: .hysplitWorkers) ?? 1
        hysplitMinHours = try c.decodeIfPresent(Int.self, forKey: .hysplitMinHours) ?? 0
        hysplitSiteList = try c.decodeIfPresent(String.self, forKey: .hysplitSiteList) ?? ""
        hysplitHeights = try c.decodeIfPresent(String.self, forKey: .hysplitHeights) ?? ""
        hysplitDiagPressure =
            try c.decodeIfPresent(Bool.self, forKey: .hysplitDiagPressure) ?? true
        hysplitDiagRainfall =
            try c.decodeIfPresent(Bool.self, forKey: .hysplitDiagRainfall) ?? true
        hysplitDiagBLH = try c.decodeIfPresent(Bool.self, forKey: .hysplitDiagBLH) ?? true
        hysplitDiagRH = try c.decodeIfPresent(Bool.self, forKey: .hysplitDiagRH) ?? true
        hysplitDiagTemp = try c.decodeIfPresent(Bool.self, forKey: .hysplitDiagTemp) ?? true
        gdasOnMissing = try c.decodeIfPresent(String.self, forKey: .gdasOnMissing) ?? "warn"
        imputePath = try c.decodeIfPresent(String.self, forKey: .imputePath)
        imputeFilled = try c.decodeIfPresent(Int.self, forKey: .imputeFilled) ?? 0
        screenPath = try c.decodeIfPresent(String.self, forKey: .screenPath)
        lagSummaryPath = try c.decodeIfPresent(String.self, forKey: .lagSummaryPath)
        clusterSummaryPath = try c.decodeIfPresent(String.self, forKey: .clusterSummaryPath)
        clusterCentroidsPath = try c.decodeIfPresent(String.self, forKey: .clusterCentroidsPath)
        clusterLabelsPath = try c.decodeIfPresent(String.self, forKey: .clusterLabelsPath)
        clusterTSVPath = try c.decodeIfPresent(String.self, forKey: .clusterTSVPath)
        backtestPath = try c.decodeIfPresent(String.self, forKey: .backtestPath)
        backtestSummary = try c.decodeIfPresent(String.self, forKey: .backtestSummary) ?? ""
        backtestPredictionsPath = try c.decodeIfPresent(
            String.self, forKey: .backtestPredictionsPath)
        figurePath = try c.decodeIfPresent(String.self, forKey: .figurePath)
        figureReport = try c.decodeIfPresent(String.self, forKey: .figureReport) ?? ""
        scmPath = try c.decodeIfPresent(String.self, forKey: .scmPath)
        scmAllSummaryPath = try c.decodeIfPresent(String.self, forKey: .scmAllSummaryPath)
        scmAllPseudoP = try c.decodeIfPresent(Double.self, forKey: .scmAllPseudoP)
        scmAllRank = try c.decodeIfPresent(Int.self, forKey: .scmAllRank)
        scmAllUnits = try c.decodeIfPresent(Int.self, forKey: .scmAllUnits) ?? 0
        scmConformalATT = try c.decodeIfPresent(Double.self, forKey: .scmConformalATT)
        scmConformalLow = try c.decodeIfPresent(Double.self, forKey: .scmConformalLow)
        scmConformalHigh = try c.decodeIfPresent(Double.self, forKey: .scmConformalHigh)
        scmConformalP = try c.decodeIfPresent(Double.self, forKey: .scmConformalP)
        scmConformalPost = try c.decodeIfPresent(Int.self, forKey: .scmConformalPost) ?? 0
        scmEventStudyPath = try c.decodeIfPresent(String.self, forKey: .scmEventStudyPath)
        scmEventStudyPre = try c.decodeIfPresent(Int.self, forKey: .scmEventStudyPre) ?? 0
        scmEventStudyPost = try c.decodeIfPresent(Int.self, forKey: .scmEventStudyPost) ?? 0
        scmPretrendVerdict = try c.decodeIfPresent(String.self, forKey: .scmPretrendVerdict) ?? ""
        scmPretrendP = try c.decodeIfPresent(Double.self, forKey: .scmPretrendP)
        scmPretrendDrift = try c.decodeIfPresent(Double.self, forKey: .scmPretrendDrift)
        scmPretrendN = try c.decodeIfPresent(Int.self, forKey: .scmPretrendN) ?? 0
        scmHonestPath = try c.decodeIfPresent(String.self, forKey: .scmHonestPath)
        scmHonestPoints =
            try c.decodeIfPresent([SCMHonestPoint].self, forKey: .scmHonestPoints) ?? []
        scmHonestATT = try c.decodeIfPresent(Double.self, forKey: .scmHonestATT)
        scmHonestSE = try c.decodeIfPresent(Double.self, forKey: .scmHonestSE)
        scmHonestBreakdownM = try c.decodeIfPresent(Double.self, forKey: .scmHonestBreakdownM)
        scmHonestBreakdownMID = try c.decodeIfPresent(Double.self, forKey: .scmHonestBreakdownMID)
        scmHonestReference = try c.decodeIfPresent(Double.self, forKey: .scmHonestReference)
        scmHonestPre = try c.decodeIfPresent(Int.self, forKey: .scmHonestPre) ?? 0
        scmHonestPost = try c.decodeIfPresent(Int.self, forKey: .scmHonestPost) ?? 0
        scmHonestMethodDone =
            try c.decodeIfPresent(String.self, forKey: .scmHonestMethodDone) ?? ""
        scmHonestCIDone = try c.decodeIfPresent(Double.self, forKey: .scmHonestCIDone)
        scmStaggeredPath = try c.decodeIfPresent(String.self, forKey: .scmStaggeredPath)
        scmStaggeredUnits =
            try c.decodeIfPresent(Int.self, forKey: .scmStaggeredUnits) ?? 0
        scmStaggeredEffect =
            try c.decodeIfPresent(Double.self, forKey: .scmStaggeredEffect)
        scmStaggeredP = try c.decodeIfPresent(Double.self, forKey: .scmStaggeredP)
        scmStaggeredMedian =
            try c.decodeIfPresent(Double.self, forKey: .scmStaggeredMedian)
        scmStaggeredEventsPath =
            try c.decodeIfPresent(String.self, forKey: .scmStaggeredEventsPath)
        scmStaggeredPoints =
            try c.decodeIfPresent([StaggeredEventPoint].self, forKey: .scmStaggeredPoints) ?? []
        worldModelPath = try c.decodeIfPresent(String.self, forKey: .worldModelPath)
        worldRolloutPath = try c.decodeIfPresent(String.self, forKey: .worldRolloutPath)
        worldRolloutSummaryPath =
            try c.decodeIfPresent(String.self, forKey: .worldRolloutSummaryPath)
        worldRolloutSpecies =
            try c.decodeIfPresent([String].self, forKey: .worldRolloutSpecies) ?? []
        worldRolloutSteps =
            try c.decodeIfPresent(Int.self, forKey: .worldRolloutSteps) ?? 0
        worldRolloutPrimary =
            try c.decodeIfPresent(String.self, forKey: .worldRolloutPrimary) ?? ""
        worldRolloutMeanDiff =
            try c.decodeIfPresent(Double.self, forKey: .worldRolloutMeanDiff)
        worldRolloutPct = try c.decodeIfPresent(Double.self, forKey: .worldRolloutPct)
        worldRolloutCertRC = try c.decodeIfPresent(Double.self, forKey: .worldRolloutCertRC)
        worldRolloutCertRho = try c.decodeIfPresent(Double.self, forKey: .worldRolloutCertRho)
        worldRolloutCertReduction =
            try c.decodeIfPresent(Double.self, forKey: .worldRolloutCertReduction)
        worldRolloutCertReliable =
            try c.decodeIfPresent(Bool.self, forKey: .worldRolloutCertReliable) ?? false
        scmLooPath = try c.decodeIfPresent(String.self, forKey: .scmLooPath)
        scmUncertaintyPath = try c.decodeIfPresent(String.self, forKey: .scmUncertaintyPath)
        scmUncertaintyMethodDone =
            try c.decodeIfPresent(String.self, forKey: .scmUncertaintyMethodDone) ?? ""
        scmUncertaintyPct = try c.decodeIfPresent(Double.self, forKey: .scmUncertaintyPct)
        scmUncertaintyATT = try c.decodeIfPresent(Double.self, forKey: .scmUncertaintyATT)
        scmUncertaintyPost = try c.decodeIfPresent(Int.self, forKey: .scmUncertaintyPost) ?? 0
        scmSimilarityPath = try c.decodeIfPresent(String.self, forKey: .scmSimilarityPath)
        scmSimilarityUnits =
            try c.decodeIfPresent([String].self, forKey: .scmSimilarityUnits) ?? []
        scmSpatialPath = try c.decodeIfPresent(String.self, forKey: .scmSpatialPath)
        scmSpatialOffsetKm = try c.decodeIfPresent(Double.self, forKey: .scmSpatialOffsetKm)
        scmSpatialBearing = try c.decodeIfPresent(Double.self, forKey: .scmSpatialBearing)
        scmSpatialFraction = try c.decodeIfPresent(Double.self, forKey: .scmSpatialFraction)
        scmSpatialPlaced = try c.decodeIfPresent(Int.self, forKey: .scmSpatialPlaced) ?? 0
        scmSpatialMissing = try c.decodeIfPresent(Int.self, forKey: .scmSpatialMissing) ?? 0
        scmDonutPath = try c.decodeIfPresent(String.self, forKey: .scmDonutPath)
        scmDonutPoints =
            try c.decodeIfPresent([SCMDonutPoint].self, forKey: .scmDonutPoints) ?? []
        scmScreenPath = try c.decodeIfPresent(String.self, forKey: .scmScreenPath)
        scmScreenKept = try c.decodeIfPresent([String].self, forKey: .scmScreenKept) ?? []
        scmScreenDropped = try c.decodeIfPresent([String].self, forKey: .scmScreenDropped) ?? []
        scmPreparedPath = try c.decodeIfPresent(String.self, forKey: .scmPreparedPath)
        scmPreparedUnits = try c.decodeIfPresent(Int.self, forKey: .scmPreparedUnits) ?? 0
        scmPreparedRowsPerUnit =
            try c.decodeIfPresent(Int.self, forKey: .scmPreparedRowsPerUnit) ?? 0
        scmPreparedDonorRatio =
            try c.decodeIfPresent(Double.self, forKey: .scmPreparedDonorRatio)
        trajectoryFeaturesPath = try c.decodeIfPresent(String.self, forKey: .trajectoryFeaturesPath)
        trajectoryFeaturesRows = try c.decodeIfPresent(Int.self, forKey: .trajectoryFeaturesRows) ?? 0
        trajectoryFeaturesCount =
            try c.decodeIfPresent(Int.self, forKey: .trajectoryFeaturesCount) ?? 0
        receptorGridPath = try c.decodeIfPresent(String.self, forKey: .receptorGridPath)
        receptorGridMethodDone =
            try c.decodeIfPresent(String.self, forKey: .receptorGridMethodDone) ?? ""
        receptorGridMatched = try c.decodeIfPresent(Int.self, forKey: .receptorGridMatched) ?? 0
        receptorGridCells = try c.decodeIfPresent(Int.self, forKey: .receptorGridCells) ?? 0
        footprintPath = try c.decodeIfPresent(String.self, forKey: .footprintPath)
        footprintTimes = try c.decodeIfPresent(Int.self, forKey: .footprintTimes) ?? 0
        footprintRegions =
            try c.decodeIfPresent([String].self, forKey: .footprintRegions) ?? []
        sourceInversionPath =
            try c.decodeIfPresent(String.self, forKey: .sourceInversionPath)
        sourceInversionContributionsPath =
            try c.decodeIfPresent(String.self, forKey: .sourceInversionContributionsPath)
        sourceInversionRollingPath =
            try c.decodeIfPresent(String.self, forKey: .sourceInversionRollingPath)
        sourceInversionIntercept =
            try c.decodeIfPresent(Double.self, forKey: .sourceInversionIntercept)
        sourceInversionAlpha =
            try c.decodeIfPresent(Double.self, forKey: .sourceInversionAlpha)
        sourceInversionR2 = try c.decodeIfPresent(Double.self, forKey: .sourceInversionR2)
        sourceInversionRMSE = try c.decodeIfPresent(Double.self, forKey: .sourceInversionRMSE)
        sourceInversionNObs =
            try c.decodeIfPresent(Int.self, forKey: .sourceInversionNObs) ?? 0
        sourceInversionTop =
            try c.decodeIfPresent(String.self, forKey: .sourceInversionTop) ?? ""
        sourceInversionTopShare =
            try c.decodeIfPresent(Double.self, forKey: .sourceInversionTopShare)
        sourceInversionRegionsCount =
            try c.decodeIfPresent(Int.self, forKey: .sourceInversionRegionsCount) ?? 0
        hysplitFeaturesPath = try c.decodeIfPresent(String.self, forKey: .hysplitFeaturesPath)
        hysplitFeaturesRows = try c.decodeIfPresent(Int.self, forKey: .hysplitFeaturesRows) ?? 0
        hysplitFeaturesCount =
            try c.decodeIfPresent(Int.self, forKey: .hysplitFeaturesCount) ?? 0
        hysplitSites = try c.decodeIfPresent(Int.self, forKey: .hysplitSites) ?? 0
        hysplitTdumps = try c.decodeIfPresent(Int.self, forKey: .hysplitTdumps) ?? 0
        gdasMissing = try c.decodeIfPresent([String].self, forKey: .gdasMissing) ?? []
        gdasKnown = try c.decodeIfPresent(Bool.self, forKey: .gdasKnown) ?? true
        gdasHave = try c.decodeIfPresent(Int.self, forKey: .gdasHave) ?? 0
        benchmarkSeriesPath = try c.decodeIfPresent(String.self, forKey: .benchmarkSeriesPath)
        benchmarkScoresPath = try c.decodeIfPresent(String.self, forKey: .benchmarkScoresPath)
        benchWMPath = try c.decodeIfPresent(String.self, forKey: .benchWMPath)
        benchWMSummaryPath = try c.decodeIfPresent(String.self, forKey: .benchWMSummaryPath)
        benchWMRows = try c.decodeIfPresent(Int.self, forKey: .benchWMRows) ?? 0
        benchWMFamiliesDone =
            try c.decodeIfPresent([String].self, forKey: .benchWMFamiliesDone) ?? []
        benchWMMethodsDone =
            try c.decodeIfPresent([String].self, forKey: .benchWMMethodsDone) ?? []
        benchWMSweep = try c.decodeIfPresent(Bool.self, forKey: .benchWMSweep) ?? false
        benchWMBest = try c.decodeIfPresent([WorldBenchBest].self, forKey: .benchWMBest) ?? []
        chronosPDPPath = try c.decodeIfPresent(String.self, forKey: .chronosPDPPath)
        chronosPDPCurves =
            try c.decodeIfPresent([PDPCurve].self, forKey: .chronosPDPCurves) ?? []
        chronosPDPVariablesDone =
            try c.decodeIfPresent([String].self, forKey: .chronosPDPVariablesDone) ?? []
        chronosPDPRows = try c.decodeIfPresent(Int.self, forKey: .chronosPDPRows) ?? 0
        chronosPDPAnchorsUsed =
            try c.decodeIfPresent(Int.self, forKey: .chronosPDPAnchorsUsed) ?? 0
        attentionPath = try c.decodeIfPresent(String.self, forKey: .attentionPath)
        attentionTimePath = try c.decodeIfPresent(String.self, forKey: .attentionTimePath)
        attentionSummaryPath =
            try c.decodeIfPresent(String.self, forKey: .attentionSummaryPath)
        attentionGroups =
            try c.decodeIfPresent([AttentionShare].self, forKey: .attentionGroups) ?? []
        attentionTimeSeries =
            try c.decodeIfPresent(SeriesPayload.self, forKey: .attentionTimeSeries)
        attentionTargetShare =
            try c.decodeIfPresent(Double.self, forKey: .attentionTargetShare)
        attentionCovariateShare =
            try c.decodeIfPresent(Double.self, forKey: .attentionCovariateShare)
        attentionNLayers = try c.decodeIfPresent(Int.self, forKey: .attentionNLayers) ?? 0
        attentionContextPatches =
            try c.decodeIfPresent(Int.self, forKey: .attentionContextPatches) ?? 0
        attentionOutputPatches =
            try c.decodeIfPresent(Int.self, forKey: .attentionOutputPatches) ?? 0
        attentionAnchorUsed =
            try c.decodeIfPresent(String.self, forKey: .attentionAnchorUsed) ?? ""
        embedVectorsPath = try c.decodeIfPresent(String.self, forKey: .embedVectorsPath)
        embedSilhouettePath =
            try c.decodeIfPresent(String.self, forKey: .embedSilhouettePath)
        embedProjectionPath =
            try c.decodeIfPresent(String.self, forKey: .embedProjectionPath)
        embedSummaryPath = try c.decodeIfPresent(String.self, forKey: .embedSummaryPath)
        embedSites = try c.decodeIfPresent(Int.self, forKey: .embedSites) ?? 0
        embedDims = try c.decodeIfPresent(Int.self, forKey: .embedDims) ?? 0
        embedKScores = try c.decodeIfPresent(Int.self, forKey: .embedKScores) ?? 0
        embedContextUsed =
            try c.decodeIfPresent(Int.self, forKey: .embedContextUsed) ?? 0
        embedPoints = try c.decodeIfPresent([EmbedPoint].self, forKey: .embedPoints) ?? []
        embedGroups = try c.decodeIfPresent([String].self, forKey: .embedGroups) ?? []
        embedSilhouette =
            try c.decodeIfPresent(SeriesPayload.self, forKey: .embedSilhouette)
        stationListPath = try c.decodeIfPresent(String.self, forKey: .stationListPath)
        stationListRows = try c.decodeIfPresent(Int.self, forKey: .stationListRows) ?? 0
        stationDataPath = try c.decodeIfPresent(String.self, forKey: .stationDataPath)
        stationDataRows = try c.decodeIfPresent(Int.self, forKey: .stationDataRows) ?? 0
        stationDataStations = try c.decodeIfPresent(Int.self, forKey: .stationDataStations) ?? 0
        stationDataPollutants =
            try c.decodeIfPresent([String].self, forKey: .stationDataPollutants) ?? []
        dateColumn = try c.decodeIfPresent(String.self, forKey: .dateColumn) ?? ""
        configPath = try c.decodeIfPresent(String.self, forKey: .configPath) ?? ""
    }
}

extension AppModel {
    /// Where the app keeps the session after each finished step — the safety net
    /// "Reopen Last Session" reads. The Qt window's `.normet` joblib is separate.
    static var lastSessionPath: String {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".normet/last_native_session.json").path
    }

    var hasLastSession: Bool {
        FileManager.default.fileExists(atPath: Self.lastSessionPath)
    }

    /// What the window is doing now, as the session a later launch can reopen.
    func sessionState() -> SessionState {
        SessionState(
            panel: panel?.rawValue,
            tablePath: tablePath,
            sourcePath: sourcePath,
            exclusionText: exclusionText,
            target: target,
            covariates: covariates.sorted(),
            timeVariables: timeVariables.sorted(),
            backend: backend,
            lightgbm: lightgbm,
            flaml: flaml,
            split: split,
            samples: samples,
            normaliseEngine: normaliseEngine,
            normaliseIntegration: normaliseIntegration,
            normaliseStrata: normaliseStrata,
            crossfitFolds: crossfitFolds,
            normaliseAuto: normaliseAuto,
            normaliseConvergenceMetric: normaliseConvergenceMetric,
            normaliseTolerance: normaliseTolerance,
            normaliseStreak: normaliseStreak,
            normaliseBatchSize: normaliseBatchSize,
            normaliseMaxSamples: normaliseMaxSamples,
            resampleOverrides: resampleOverrides,
            poolSource: poolSource,
            poolPath: poolPath,
            oxO3Column: oxO3Column,
            oxNO2Column: oxNO2Column,
            oxNOColumn: oxNOColumn,
            oxUnit: oxUnit,
            regimePrecursors: regimePrecursors.sorted(),
            pathThermalVars: pathThermalVars.sorted(),
            pathConditionalK: pathConditionalK,
            pathLogTransform: pathLogTransform,
            pathDecoupleDirectThermal: pathDecoupleDirectThermal,
            pathHeatingBase: pathHeatingBase,
            tracerColumn: tracerColumn,
            tracerBgMode: tracerBgMode,
            simexNoisyVar: simexNoisyVar,
            simexNoiseSD: simexNoiseSD,
            simexNoiseMode: simexNoiseMode,
            simexExtrap: simexExtrap,
            simexReplicates: simexReplicates,
            simexErrorAutocorr: simexErrorAutocorr,
            decomposeMethod: decomposeMethod,
            decomposeAttribution: decomposeAttribution,
            decomposeGroups: decomposeGroups,
            decomposeInteractions: decomposeInteractions,
            decomposeEngine: decomposeEngine,
            decomposeEstimate: decomposeEstimate,
            chronosMode: chronosMode,
            chronosEstimate: chronosEstimate,
            chronosLogTransform: chronosLogTransform,
            chronosPairing: chronosPairing,
            chronosPointEstimate: chronosPointEstimate,
            chronosDebiasResidual: chronosDebiasResidual,
            chronosGateSurprise: chronosGateSurprise,
            chronosSurpriseTau: chronosSurpriseTau,
            chronosDraws: chronosDraws,
            chronosDevice: chronosDevice,
            chronosModelPath: chronosModelPath,
            finetuneMode: finetuneMode,
            finetuneSteps: finetuneSteps,
            finetuneOutput: finetuneOutput,
            saveEstimatorOutput: saveEstimatorOutput,
            imputeColumn: imputeColumn,
            imputeDirection: imputeDirection,
            imputeMaxGap: imputeMaxGap,
            imputeUseMet: imputeUseMet,
            screenMaxValue: screenMaxValue,
            screenFlatline: screenFlatline,
            screenIQRRule: screenIQRRule,
            screenMetBounds: screenMetBounds,
            screenGroup: screenGroup,
            screenNegative: screenNegative,
            lagDriver: lagDriver,
            lagMaxLag: lagMaxLag,
            lagPrewhiten: lagPrewhiten,
            figureKind: figureKind,
            figurePreset: figurePreset,
            figureWidth: figureWidth,
            figureHeight: figureHeight,
            figureFormat: figureFormat,
            rollingWindowDays: rollingWindowDays,
            rollingStepDays: rollingStepDays,
            multiscaleFastDays: multiscaleFastDays,
            multiscaleMesoDays: multiscaleMesoDays,
            multiscaleSlowDays: multiscaleSlowDays,
            multiscaleSamples: multiscaleSamples,
            benchFamily: benchFamily,
            benchDays: benchDays,
            networkPanelPath: networkPanelPath,
            networkDateCol: networkDateCol,
            networkUnitCol: networkUnitCol,
            networkValueCol: networkValueCol,
            networkSamples: networkSamples,
            embedContextLength: embedContextLength,
            embedGroupCol: embedGroupCol,
            embedKMin: embedKMin,
            embedKMax: embedKMax,
            embedMetric: embedMetric,
            embedProjection: embedProjection,
            embedSeed: embedSeed,
            panelPath: panelPath,
            treatedUnit: treatedUnit,
            cutoff: cutoff,
            footprintSpecs: footprintSpecs,
            transportSeries: transportSeries,
            metHead: metHead,
            cvFolds: cvFolds,
            cvGap: cvGap,
            polarValue: polarValue,
            polarWindDirection: polarWindDirection,
            polarWindSpeed: polarWindSpeed,
            polarStatistic: polarStatistic,
            metSite: metSite,
            metLat: metLat,
            metLon: metLon,
            metFrom: metFrom,
            metTo: metTo,
            stationProvider: stationProvider,
            stationSource: stationSource,
            stationCountry: stationCountry,
            stationKey: stationKey,
            stationPollutants: stationPollutants,
            stationCodes: stationCodes,
            stationFrom: stationFrom,
            stationTo: stationTo,
            stationMet: stationMet,
            runArchive: runArchive,
            cycleColumn: cycleColumn,
            reportRun: reportRun,
            assistantProviderId: assistantProviderId,
            assistantModel: assistantModel,
            assistantEffort: assistantEffort,
            assistantKey: assistantKey,
            assistantBaseURL: assistantBaseURL,
            language: language.rawValue,
            enginePath: enginePath,
            backtestHorizon: backtestHorizon,
            backtestStride: backtestStride,
            backtestCalibrate: backtestCalibrate,
            backtestCalibrationFrac: backtestCalibrationFrac,
            clusterTdumps: clusterTdumps,
            clusterMetric: clusterMetric,
            clusterUseRust: clusterUseRust,
            clusterCount: clusterCount,
            clusterMinHours: clusterMinHours,
            clusterSummarise: clusterSummarise,
            seriesColumn: seriesColumn,
            trendSeasonal: trendSeasonal,
            trendSegments: trendSegments,
            trendBootstrap: trendBootstrap,
            trendAggregate: trendAggregate,
            trendScheme: trendScheme,
            trendEstimator: trendEstimator,
            trendBlock: trendBlock,
            trendSeed: trendSeed,
            eventsMethod: eventsMethod,
            eventsK: eventsK,
            eventsAlpha: eventsAlpha,
            eventsMinLength: eventsMinLength,
            eventsDirection: eventsDirection,
            normalisedPath: normalisedPath,
            latestRun: latestRun,
            latestResultRun: latestResultRun,
            runStatisticsPath: runStatisticsPath,
            decompositionPath: decompositionPath,
            decompositionInteractionsPath: decompositionInteractionsPath,
            eventsPath: eventsPath,
            eventScorePath: eventScorePath,
            reportPath: reportPath,
            screenMinValue: screenMinValue,
            screenBounds: screenBounds,
            lagMaxAR: lagMaxAR,
            lagAlpha: lagAlpha,
            lagFreq: lagFreq,
            imputeQuantiles: imputeQuantiles,
            imputeCalibrate: imputeCalibrate,
            chronosContextLength: chronosContextLength,
            chronosPredictionLength: chronosPredictionLength,
            chronosQuantiles: chronosQuantiles,
            chronosSaveBank: chronosSaveBank,
            chronosBankPath: chronosBankPath,
            finetuneBatchSize: finetuneBatchSize,
            finetuneLearningRate: finetuneLearningRate,
            backtestPredictions: backtestPredictions,
            figureDPI: figureDPI,
            figureTitle: figureTitle,
            figureShowTSV: figureShowTSV,
            figureShapleyMean: figureShapleyMean,
            figurePanelLetters: figurePanelLetters,
            figurePanelStyle: figurePanelStyle,
            figurePanelBold: figurePanelBold,
            figurePanelStart: figurePanelStart,
            figureFormulas: figureFormulas,
            figureLegendLoc: figureLegendLoc,
            figureLegendColumns: figureLegendColumns,
            figureLegendSize: figureLegendSize,
            figureLegendFrame: figureLegendFrame,
            figureLineWidth: figureLineWidth,
            figureMarkerSize: figureMarkerSize,
            figureTickSize: figureTickSize,
            figureTickRotation: figureTickRotation,
            figureColorbarLoc: figureColorbarLoc,
            figureColorbarWidth: figureColorbarWidth,
            figureColorbarHeight: figureColorbarHeight,
            networkFactors: networkFactors,
            worldTargets: worldTargets,
            worldModelBackend: worldModelBackend,
            worldModelSamples: worldModelSamples,
            worldModelMethod: worldModelMethod,
            worldModelInteractions: worldModelInteractions,
            worldModelUnpaired: worldModelUnpaired,
            worldModelBackground: worldModelBackground,
            worldModelSeed: worldModelSeed,
            worldRolloutStart: worldRolloutStart,
            worldRolloutEnd: worldRolloutEnd,
            worldRolloutScenario: worldRolloutScenario,
            worldRolloutScale: worldRolloutScale,
            worldRolloutShifts: worldRolloutShifts,
            worldRolloutSpeciesScale: worldRolloutSpeciesScale,
            worldRolloutBoots: worldRolloutBoots,
            worldRolloutBlockHours: worldRolloutBlockHours,
            worldRolloutCarryover: worldRolloutCarryover,
            chemCutoffDays: chemCutoffDays,
            chemSplits: chemSplits,
            chemLogTransform: chemLogTransform,
            chemUnpaired: chemUnpaired,
            chemWritePairs: chemWritePairs,
            eventsAdaptive: eventsAdaptive,
            eventsContextLength: eventsContextLength,
            eventsPredictionLength: eventsPredictionLength,
            normaliseControlVariates: normaliseControlVariates,
            normaliseBlockMode: normaliseBlockMode,
            normaliseBlockHours: normaliseBlockHours,
            normaliseDMLCutoffDays: normaliseDMLCutoffDays,
            normaliseDMLHarmonics: normaliseDMLHarmonics,
            decomposePermutations: decomposePermutations,
            rollingSamples: rollingSamples,
            pdpVariables: pdpVariables,
            pdpGridPoints: pdpGridPoints,
            pdpKind: pdpKind,
            pdpBins: pdpBins,
            chronosPDPVars: chronosPDPVars,
            chronosPDPAnchors: chronosPDPAnchors,
            chronosPDPGrid: chronosPDPGrid,
            chronosPDPHorizon: chronosPDPHorizon,
            chronosPDPRange: chronosPDPRange,
            chronosPDPPastOnly: chronosPDPPastOnly,
            attentionAnchor: attentionAnchor,
            attentionHorizon: attentionHorizon,
            attentionPastOnly: attentionPastOnly,
            attentionLayers: attentionLayers,
            uncertaintyModels: uncertaintyModels,
            uncertaintyBackend: uncertaintyBackend,
            uncertaintyResample: uncertaintyResample,
            uncertaintySeed: uncertaintySeed,
            uncertaintyCores: uncertaintyCores,
            uncertaintyModelConfig: uncertaintyModelConfig,
            benchLambda: benchLambda,
            benchFloorQuantile: benchFloorQuantile,
            benchSeed: benchSeed,
            benchEventStartDay: benchEventStartDay,
            benchEventDurationDays: benchEventDurationDays,
            benchEventReductionPct: benchEventReductionPct,
            benchTrendPct: benchTrendPct,
            benchNoiseSD: benchNoiseSD,
            benchShuffle: benchShuffle,
            benchWMKind: benchWMKind,
            benchWMFamilies: benchWMFamilies,
            benchWMLambdas: benchWMLambdas,
            benchWMMethods: benchWMMethods,
            benchWMDays: benchWMDays,
            benchWMSamples: benchWMSamples,
            benchWMNoise: benchWMNoise,
            benchWMSeed: benchWMSeed,
            reportTitle: reportTitle,
            reportFormat: reportFormat,
            reportEmbedFigure: reportEmbedFigure,
            scmBackend: scmBackend,
            scmDonors: scmDonors,
            scmDateCol: scmDateCol,
            scmUnitCol: scmUnitCol,
            scmOutcomeCol: scmOutcomeCol,
            scmCovariates: scmCovariates,
            scmResampleVars: scmResampleVars,
            scmDeweatherMethod: scmDeweatherMethod,
            scmSpilloverColumn: scmSpilloverColumn,
            invertDateCol: invertDateCol,
            invertUnitCol: invertUnitCol,
            invertValueCol: invertValueCol,
            invertRegionCols: invertRegionCols,
            invertSpatialAlpha: invertSpatialAlpha,
            invertSpatialScaleKm: invertSpatialScaleKm,
            invertBootstraps: invertBootstraps,
            invertSeed: invertSeed,
            clusterSite: clusterSite,
            clusterMaxClusters: clusterMaxClusters,
            clusterPoints: clusterPoints,
            clusterZScale: clusterZScale,
            clusterTolerance: clusterTolerance,
            clusterDateCol: clusterDateCol,
            separabilityNonlinear: separabilityNonlinear,
            separabilitySeed: separabilitySeed,
            metFeatureGroup: metFeatureGroup,
            metFeatureTau: metFeatureTau,
            metFeatureTempUnit: metFeatureTempUnit,
            rollingCores: rollingCores,
            benchStartDate: benchStartDate,
            benchFrequency: benchFrequency,
            scmPlaceboPlace: scmPlaceboPlace,
            scmPlaceboEvery: scmPlaceboEvery,
            scmPlaceboPath: scmPlaceboPath,
            scmLatCol: scmLatCol,
            scmLonCol: scmLonCol,
            scmConformalPerm: scmConformalPerm,
            scmPretrendAlpha: scmPretrendAlpha,
            scmUncertaintyMethod: scmUncertaintyMethod,
            scmUncertaintyB: scmUncertaintyB,
            scmSimilarityKeep: scmSimilarityKeep,
            scmSimilarityMethod: scmSimilarityMethod,
            scmDonutRadii: scmDonutRadii,
            scmDonutMinDonors: scmDonutMinDonors,
            scmScreenMinKm: scmScreenMinKm,
            scmScreenMaxKm: scmScreenMaxKm,
            scmScreenSectors: scmScreenSectors,
            scmScreenNSectors: scmScreenNSectors,
            scmPrepareMinCoverage: scmPrepareMinCoverage,
            scmPrepareFreq: scmPrepareFreq,
            scmHonestMethod: scmHonestMethod,
            scmHonestCI: scmHonestCI,
            scmHonestHorizon: scmHonestHorizon,
            scmHonestGrid: scmHonestGrid,
            scmStaggeredTreated: scmStaggeredTreated,
            scmStaggeredCutoffs: scmStaggeredCutoffs,
            scmStaggeredIncludeNYT: scmStaggeredIncludeNYT,
            scmStaggeredHorizon: scmStaggeredHorizon,
            scmStaggeredBackend: scmStaggeredBackend,
            scmMLBackend: scmMLBackend,
            scmMLBudget: scmMLBudget,
            scmBayesDraws: scmBayesDraws,
            scmPlaceboMinPre: scmPlaceboMinPre,
            scmConformalRefit: scmConformalRefit,
            trajPrefix: trajPrefix,
            trajPhysics: trajPhysics,
            trajMinHours: trajMinHours,
            trajRegionFile: trajRegionFile,
            trajRegionFiles: trajRegionFiles,
            footprintBLHCoupled: footprintBLHCoupled,
            footprintDecayHours: footprintDecayHours,
            footprintScavenging: footprintScavenging,
            physicsBLHFactor: physicsBLHFactor,
            physicsMinBLH: physicsMinBLH,
            physicsFallbackOn: physicsFallbackOn,
            physicsFallbackHeight: physicsFallbackHeight,
            physicsHorizons: physicsHorizons,
            receptorSeries: receptorSeries,
            receptorValueCol: receptorValueCol,
            receptorMethod: receptorMethod,
            receptorGridRes: receptorGridRes,
            receptorMinCount: receptorMinCount,
            inversionMatrix: inversionMatrix,
            inversionSeries: inversionSeries,
            inversionValueCol: inversionValueCol,
            inversionAlpha: inversionAlpha,
            inversionNonNegative: inversionNonNegative,
            inversionBootstraps: inversionBootstraps,
            inversionSeed: inversionSeed,
            inversionWindowDays: inversionWindowDays,
            inversionStepDays: inversionStepDays,
            hysplitExec: hysplitExec,
            hysplitMetDir: hysplitMetDir,
            hysplitWorkDir: hysplitWorkDir,
            hysplitFrom: hysplitFrom,
            hysplitTo: hysplitTo,
            hysplitStepH: hysplitStepH,
            hysplitLat: hysplitLat,
            hysplitLon: hysplitLon,
            hysplitHeight: hysplitHeight,
            hysplitHoursBack: hysplitHoursBack,
            hysplitWorkers: hysplitWorkers,
            hysplitMinHours: hysplitMinHours,
            hysplitSiteList: hysplitSiteList,
            hysplitHeights: hysplitHeights,
            hysplitDiagPressure: hysplitDiagPressure,
            hysplitDiagRainfall: hysplitDiagRainfall,
            hysplitDiagBLH: hysplitDiagBLH,
            hysplitDiagRH: hysplitDiagRH,
            hysplitDiagTemp: hysplitDiagTemp,
            gdasOnMissing: gdasOnMissing,
            imputePath: imputePath,
            imputeFilled: imputeFilled,
            screenPath: screenPath,
            lagSummaryPath: lagSummaryPath,
            clusterSummaryPath: clusterSummaryPath,
            clusterCentroidsPath: clusterCentroidsPath,
            clusterLabelsPath: clusterLabelsPath,
            clusterTSVPath: clusterTSVPath,
            backtestPath: backtestPath,
            backtestSummary: backtestSummary,
            backtestPredictionsPath: backtestPredictionsPath,
            figurePath: figurePath,
            figureReport: figureReport,
            scmPath: scmPath,
            scmAllSummaryPath: scmAllSummaryPath,
            scmAllPseudoP: scmAllPseudoP,
            scmAllRank: scmAllRank,
            scmAllUnits: scmAllUnits,
            scmConformalATT: scmConformalATT,
            scmConformalLow: scmConformalLow,
            scmConformalHigh: scmConformalHigh,
            scmConformalP: scmConformalP,
            scmConformalPost: scmConformalPost,
            scmEventStudyPath: scmEventStudyPath,
            scmEventStudyPre: scmEventStudyPre,
            scmEventStudyPost: scmEventStudyPost,
            scmPretrendVerdict: scmPretrendVerdict,
            scmPretrendP: scmPretrendP,
            scmPretrendDrift: scmPretrendDrift,
            scmPretrendN: scmPretrendN,
            scmHonestPath: scmHonestPath,
            scmHonestPoints: scmHonestPoints,
            scmHonestATT: scmHonestATT,
            scmHonestSE: scmHonestSE,
            scmHonestBreakdownM: scmHonestBreakdownM,
            scmHonestBreakdownMID: scmHonestBreakdownMID,
            scmHonestReference: scmHonestReference,
            scmHonestPre: scmHonestPre,
            scmHonestPost: scmHonestPost,
            scmHonestMethodDone: scmHonestMethodDone,
            scmHonestCIDone: scmHonestCIDone,
            scmStaggeredPath: scmStaggeredPath,
            scmStaggeredUnits: scmStaggeredUnits,
            scmStaggeredEffect: scmStaggeredEffect,
            scmStaggeredP: scmStaggeredP,
            scmStaggeredMedian: scmStaggeredMedian,
            scmStaggeredEventsPath: scmStaggeredEventsPath,
            scmStaggeredPoints: scmStaggeredPoints,
            worldModelPath: worldModelPath,
            worldRolloutPath: worldRolloutPath,
            worldRolloutSummaryPath: worldRolloutSummaryPath,
            worldRolloutSpecies: worldRolloutSpecies,
            worldRolloutSteps: worldRolloutSteps,
            worldRolloutPrimary: worldRolloutPrimary,
            worldRolloutMeanDiff: worldRolloutMeanDiff,
            worldRolloutPct: worldRolloutPct,
            worldRolloutCertRC: worldRolloutCertRC,
            worldRolloutCertRho: worldRolloutCertRho,
            worldRolloutCertReduction: worldRolloutCertReduction,
            worldRolloutCertReliable: worldRolloutCertReliable,
            scmLooPath: scmLooPath,
            scmUncertaintyPath: scmUncertaintyPath,
            scmUncertaintyMethodDone: scmUncertaintyMethodDone,
            scmUncertaintyPct: scmUncertaintyPct,
            scmUncertaintyATT: scmUncertaintyATT,
            scmUncertaintyPost: scmUncertaintyPost,
            scmSimilarityPath: scmSimilarityPath,
            scmSimilarityUnits: scmSimilarityUnits,
            scmSpatialPath: scmSpatialPath,
            scmSpatialOffsetKm: scmSpatialOffsetKm,
            scmSpatialBearing: scmSpatialBearing,
            scmSpatialFraction: scmSpatialFraction,
            scmSpatialPlaced: scmSpatialPlaced,
            scmSpatialMissing: scmSpatialMissing,
            scmDonutPath: scmDonutPath,
            scmDonutPoints: scmDonutPoints,
            scmScreenPath: scmScreenPath,
            scmScreenKept: scmScreenKept,
            scmScreenDropped: scmScreenDropped,
            scmPreparedPath: scmPreparedPath,
            scmPreparedUnits: scmPreparedUnits,
            scmPreparedRowsPerUnit: scmPreparedRowsPerUnit,
            scmPreparedDonorRatio: scmPreparedDonorRatio,
            trajectoryFeaturesPath: trajectoryFeaturesPath,
            trajectoryFeaturesRows: trajectoryFeaturesRows,
            trajectoryFeaturesCount: trajectoryFeaturesCount,
            receptorGridPath: receptorGridPath,
            receptorGridMethodDone: receptorGridMethodDone,
            receptorGridMatched: receptorGridMatched,
            receptorGridCells: receptorGridCells,
            footprintPath: footprintPath,
            footprintTimes: footprintTimes,
            footprintRegions: footprintRegions,
            sourceInversionPath: sourceInversionPath,
            sourceInversionContributionsPath: sourceInversionContributionsPath,
            sourceInversionRollingPath: sourceInversionRollingPath,
            sourceInversionIntercept: sourceInversionIntercept,
            sourceInversionAlpha: sourceInversionAlpha,
            sourceInversionR2: sourceInversionR2,
            sourceInversionRMSE: sourceInversionRMSE,
            sourceInversionNObs: sourceInversionNObs,
            sourceInversionTop: sourceInversionTop,
            sourceInversionTopShare: sourceInversionTopShare,
            sourceInversionRegionsCount: sourceInversionRegionsCount,
            hysplitFeaturesPath: hysplitFeaturesPath,
            hysplitFeaturesRows: hysplitFeaturesRows,
            hysplitFeaturesCount: hysplitFeaturesCount,
            hysplitSites: hysplitSites,
            hysplitTdumps: hysplitTdumps,
            gdasMissing: gdasMissing,
            gdasKnown: gdasKnown,
            gdasHave: gdasHave,
            benchmarkSeriesPath: benchmarkSeriesPath,
            benchmarkScoresPath: benchmarkScoresPath,
            benchWMPath: benchWMPath,
            benchWMSummaryPath: benchWMSummaryPath,
            benchWMRows: benchWMRows,
            benchWMFamiliesDone: benchWMFamiliesDone,
            benchWMMethodsDone: benchWMMethodsDone,
            benchWMSweep: benchWMSweep,
            benchWMBest: benchWMBest,
            chronosPDPPath: chronosPDPPath,
            chronosPDPCurves: chronosPDPCurves,
            chronosPDPVariablesDone: chronosPDPVariablesDone,
            chronosPDPRows: chronosPDPRows,
            chronosPDPAnchorsUsed: chronosPDPAnchorsUsed,
            attentionPath: attentionPath,
            attentionTimePath: attentionTimePath,
            attentionSummaryPath: attentionSummaryPath,
            attentionGroups: attentionGroups,
            attentionTimeSeries: attentionTimeSeries,
            attentionTargetShare: attentionTargetShare,
            attentionCovariateShare: attentionCovariateShare,
            attentionNLayers: attentionNLayers,
            attentionContextPatches: attentionContextPatches,
            attentionOutputPatches: attentionOutputPatches,
            attentionAnchorUsed: attentionAnchorUsed,
            embedVectorsPath: embedVectorsPath,
            embedSilhouettePath: embedSilhouettePath,
            embedProjectionPath: embedProjectionPath,
            embedSummaryPath: embedSummaryPath,
            embedSites: embedSites,
            embedDims: embedDims,
            embedKScores: embedKScores,
            embedContextUsed: embedContextUsed,
            embedPoints: embedPoints,
            embedGroups: embedGroups,
            embedSilhouette: embedSilhouette,
            stationListPath: stationListPath,
            stationListRows: stationListRows,
            stationDataPath: stationDataPath,
            stationDataRows: stationDataRows,
            stationDataStations: stationDataStations,
            stationDataPollutants: stationDataPollutants,
            dateColumn: dateColumn,
            configPath: configPath)
    }

    /// Write the session where the analyst asks. Throws so the caller can say why.
    func saveSession(to path: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(sessionState()).write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    /// Read a session file and put the window back into it: the table first, then
    /// every step's settings, then the result files that still exist.
    func loadSession(from path: String) async {
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let state = try JSONDecoder().decode(SessionState.self, from: data)
            await applySession(state)
        } catch {
            errorText = language.text(
                "The session could not be read: \(error.localizedDescription)",
                "无法读取会话：\(error.localizedDescription)")
        }
    }

    /// The last session kept after a finished step, if there is one.
    func reopenLastSession() async {
        guard hasLastSession else {
            errorText = language.text(
                "No session has been kept yet: one is after each step that finishes.",
                "还没有保存过会话：每个步骤完成后会自动保存。")
            return
        }
        await loadSession(from: Self.lastSessionPath)
    }

    /// Keep the session off the main thread; a step has finished, and a later
    /// launch can reopen exactly this. Best effort: a failed write must not
    /// disturb the run that just succeeded.
    func autosaveSession() {
        guard tablePath != nil else { return }
        let state = sessionState()
        let path = Self.lastSessionPath
        Task.detached(priority: .utility) {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            guard let data = try? encoder.encode(state) else { return }
            try? data.write(to: URL(fileURLWithPath: path), options: .atomic)
        }
    }

    private func applySession(_ state: SessionState) async {
        guard let path = state.tablePath else {
            errorText = language.text("The session names no table.", "会话中没有表格。")
            return
        }
        guard FileManager.default.fileExists(atPath: path) else {
            errorText = language.text(
                "The session's table is gone: \(path)", "会话的表格已不存在：\(path)")
            return
        }
        await load(path: path)
        sourcePath = state.sourcePath ?? path
        exclusionText = state.exclusionText
        target = state.target
        covariates = Set(state.covariates)
        timeVariables = Set(state.timeVariables)
        backend = state.backend
        lightgbm = state.lightgbm
        flaml = state.flaml
        split = state.split
        samples = state.samples
        normaliseEngine = state.normaliseEngine
        normaliseIntegration = state.normaliseIntegration
        normaliseStrata = state.normaliseStrata
        crossfitFolds = state.crossfitFolds
        normaliseAuto = state.normaliseAuto
        normaliseConvergenceMetric = state.normaliseConvergenceMetric
        normaliseTolerance = state.normaliseTolerance
        normaliseStreak = state.normaliseStreak
        normaliseBatchSize = state.normaliseBatchSize
        normaliseMaxSamples = state.normaliseMaxSamples
        resampleOverrides = state.resampleOverrides
        poolSource = state.poolSource
        poolPath = state.poolPath
        // A custom resample dataset is a loaded table, not just a path: without
        // it `canNormalise` stays false even though the session names the file.
        if state.poolSource == "custom", let savedPool = state.poolPath,
            FileManager.default.fileExists(atPath: savedPool)
        {
            await choosePool(savedPool)
        }
        oxO3Column = state.oxO3Column
        oxNO2Column = state.oxNO2Column
        oxNOColumn = state.oxNOColumn
        oxUnit = state.oxUnit
        regimePrecursors = Set(state.regimePrecursors)
        pathThermalVars = Set(state.pathThermalVars)
        pathConditionalK = state.pathConditionalK
        pathLogTransform = state.pathLogTransform
        pathDecoupleDirectThermal = state.pathDecoupleDirectThermal
        pathHeatingBase = state.pathHeatingBase
        tracerColumn = state.tracerColumn
        tracerBgMode = state.tracerBgMode
        simexNoisyVar = state.simexNoisyVar
        simexNoiseSD = state.simexNoiseSD
        simexNoiseMode = state.simexNoiseMode
        simexExtrap = state.simexExtrap
        simexReplicates = state.simexReplicates
        simexErrorAutocorr = state.simexErrorAutocorr
        decomposeMethod = state.decomposeMethod
        decomposeAttribution = state.decomposeAttribution
        decomposeGroups = state.decomposeGroups
        decomposeInteractions = state.decomposeInteractions
        decomposeEngine = state.decomposeEngine
        decomposeEstimate = state.decomposeEstimate
        chronosMode = state.chronosMode
        chronosEstimate = state.chronosEstimate
        chronosLogTransform = state.chronosLogTransform
        chronosPairing = state.chronosPairing
        chronosPointEstimate = state.chronosPointEstimate
        chronosDebiasResidual = state.chronosDebiasResidual
        chronosGateSurprise = state.chronosGateSurprise
        chronosSurpriseTau = state.chronosSurpriseTau
        chronosDraws = state.chronosDraws
        chronosDevice = state.chronosDevice
        chronosModelPath = state.chronosModelPath
        finetuneMode = state.finetuneMode
        finetuneSteps = state.finetuneSteps
        finetuneOutput = state.finetuneOutput
        saveEstimatorOutput = state.saveEstimatorOutput
        // The load already chose a numeric column; a saved one is applied only
        // when the table still has it, so an old session does not empty the picker.
        if let saved = table?.numericFields.first(where: { $0.name == state.imputeColumn })?.name {
            imputeColumn = saved
        }
        imputeDirection = state.imputeDirection
        imputeMaxGap = state.imputeMaxGap
        imputeUseMet = state.imputeUseMet
        screenMaxValue = state.screenMaxValue
        screenFlatline = state.screenFlatline
        screenIQRRule = state.screenIQRRule
        screenMetBounds = state.screenMetBounds
        screenGroup = state.screenGroup
        screenNegative = state.screenNegative
        lagDriver = state.lagDriver
        lagMaxLag = state.lagMaxLag
        lagPrewhiten = state.lagPrewhiten
        figureKind = state.figureKind
        figurePreset = state.figurePreset
        figureWidth = state.figureWidth
        figureHeight = state.figureHeight
        figureFormat = state.figureFormat
        rollingWindowDays = state.rollingWindowDays
        rollingStepDays = state.rollingStepDays
        multiscaleFastDays = state.multiscaleFastDays
        multiscaleMesoDays = state.multiscaleMesoDays
        multiscaleSlowDays = state.multiscaleSlowDays
        multiscaleSamples = state.multiscaleSamples
        benchFamily = state.benchFamily
        benchDays = state.benchDays
        networkPanelPath = state.networkPanelPath
        networkDateCol = state.networkDateCol
        networkUnitCol = state.networkUnitCol
        networkValueCol = state.networkValueCol
        networkSamples = state.networkSamples
        embedContextLength = state.embedContextLength
        embedGroupCol = state.embedGroupCol
        embedKMin = state.embedKMin
        embedKMax = state.embedKMax
        embedMetric = state.embedMetric
        embedProjection = state.embedProjection
        embedSeed = state.embedSeed
        panelPath = state.panelPath
        treatedUnit = state.treatedUnit
        cutoff = state.cutoff
        footprintSpecs = state.footprintSpecs
        transportSeries = state.transportSeries
        metHead = state.metHead
        cvFolds = state.cvFolds
        cvGap = state.cvGap
        polarValue = state.polarValue
        polarWindDirection = state.polarWindDirection
        polarWindSpeed = state.polarWindSpeed
        polarStatistic = state.polarStatistic
        metSite = state.metSite
        metLat = state.metLat
        metLon = state.metLon
        metFrom = state.metFrom
        metTo = state.metTo
        stationProvider = state.stationProvider
        stationSource = state.stationSource
        stationCountry = state.stationCountry
        stationKey = state.stationKey
        stationPollutants = state.stationPollutants
        stationCodes = state.stationCodes
        stationFrom = state.stationFrom
        stationTo = state.stationTo
        stationMet = state.stationMet
        runArchive = state.runArchive
        cycleColumn = state.cycleColumn
        reportRun = state.reportRun
        assistantProviderId = state.assistantProviderId
        assistantModel = state.assistantModel
        assistantEffort = state.assistantEffort
        assistantKey = state.assistantKey
        assistantBaseURL = state.assistantBaseURL
        assistantChat.adoptSessionChoice(
            providerID: state.assistantProviderId,
            model: state.assistantModel,
            baseURL: state.assistantBaseURL)
        language = Language(rawValue: state.language) ?? .english
        enginePath = state.enginePath
        backtestHorizon = state.backtestHorizon
        backtestStride = state.backtestStride
        backtestCalibrate = state.backtestCalibrate
        backtestCalibrationFrac = state.backtestCalibrationFrac
        clusterTdumps = state.clusterTdumps
        clusterMetric = state.clusterMetric
        clusterUseRust = state.clusterUseRust
        clusterCount = state.clusterCount
        clusterMinHours = state.clusterMinHours
        clusterSummarise = state.clusterSummarise
        seriesColumn = state.seriesColumn
        trendSeasonal = state.trendSeasonal
        trendSegments = state.trendSegments
        trendBootstrap = state.trendBootstrap
        trendAggregate = state.trendAggregate
        trendScheme = state.trendScheme
        trendEstimator = state.trendEstimator
        trendBlock = state.trendBlock
        trendSeed = state.trendSeed
        eventsMethod = state.eventsMethod
        eventsK = state.eventsK
        eventsAlpha = state.eventsAlpha
        eventsMinLength = state.eventsMinLength
        eventsDirection = state.eventsDirection
        if let raw = state.panel, let restored = Panel(rawValue: raw) { panel = restored }
        if let normalised = state.normalisedPath,
            FileManager.default.fileExists(atPath: normalised)
        {
            await readResult(normalised)
        }
        if let run = state.latestRun, FileManager.default.fileExists(atPath: run) {
            trained = TrainedModel(runPath: run, settings: fitSettings, tableRevision: tableRevision)
            latestRun = run
            latestResultRun = state.latestResultRun
            if let stats = state.runStatisticsPath,
                FileManager.default.fileExists(atPath: stats)
            {
                runStatisticsPath = stats
                await readStatistics(stats)
            }
        }
        if let decomposition = state.decompositionPath,
            FileManager.default.fileExists(atPath: decomposition)
        {
            await readDecomposition(decomposition)
        }
        if let interactions = state.decompositionInteractionsPath,
            FileManager.default.fileExists(atPath: interactions)
        {
            decompositionInteractionsPath = interactions
        }
        if let events = state.eventsPath, FileManager.default.fileExists(atPath: events) {
            await readEvents(events)
        }
        if let report = state.reportPath, FileManager.default.fileExists(atPath: report) {
            reportPath = report
        }
        screenMinValue = state.screenMinValue
        screenBounds = state.screenBounds
        lagMaxAR = state.lagMaxAR
        lagAlpha = state.lagAlpha
        lagFreq = state.lagFreq
        imputeQuantiles = state.imputeQuantiles
        imputeCalibrate = state.imputeCalibrate
        chronosContextLength = state.chronosContextLength
        chronosPredictionLength = state.chronosPredictionLength
        chronosQuantiles = state.chronosQuantiles
        chronosSaveBank = state.chronosSaveBank
        chronosBankPath = state.chronosBankPath
        finetuneBatchSize = state.finetuneBatchSize
        finetuneLearningRate = state.finetuneLearningRate
        backtestPredictions = state.backtestPredictions
        figureDPI = state.figureDPI
        figureTitle = state.figureTitle
        figureShowTSV = state.figureShowTSV
        figureShapleyMean = state.figureShapleyMean
        figurePanelLetters = state.figurePanelLetters
        figurePanelStyle = state.figurePanelStyle
        figurePanelBold = state.figurePanelBold
        figurePanelStart = state.figurePanelStart
        figureFormulas = state.figureFormulas
        figureLegendLoc = state.figureLegendLoc
        figureLegendColumns = state.figureLegendColumns
        figureLegendSize = state.figureLegendSize
        figureLegendFrame = state.figureLegendFrame
        figureLineWidth = state.figureLineWidth
        figureMarkerSize = state.figureMarkerSize
        figureTickSize = state.figureTickSize
        figureTickRotation = state.figureTickRotation
        figureColorbarLoc = state.figureColorbarLoc
        figureColorbarWidth = state.figureColorbarWidth
        figureColorbarHeight = state.figureColorbarHeight
        networkFactors = state.networkFactors
        worldTargets = state.worldTargets
        worldModelBackend = state.worldModelBackend
        worldModelSamples = state.worldModelSamples
        worldModelMethod = state.worldModelMethod
        worldModelInteractions = state.worldModelInteractions
        worldModelUnpaired = state.worldModelUnpaired
        worldModelBackground = state.worldModelBackground
        worldModelSeed = state.worldModelSeed
        worldRolloutStart = state.worldRolloutStart
        worldRolloutEnd = state.worldRolloutEnd
        worldRolloutScenario = state.worldRolloutScenario
        worldRolloutScale = state.worldRolloutScale
        worldRolloutShifts = state.worldRolloutShifts
        worldRolloutSpeciesScale = state.worldRolloutSpeciesScale
        worldRolloutBoots = state.worldRolloutBoots
        worldRolloutBlockHours = state.worldRolloutBlockHours
        worldRolloutCarryover = state.worldRolloutCarryover
        chemCutoffDays = state.chemCutoffDays
        chemSplits = state.chemSplits
        chemLogTransform = state.chemLogTransform
        chemUnpaired = state.chemUnpaired
        chemWritePairs = state.chemWritePairs
        eventsAdaptive = state.eventsAdaptive
        eventsContextLength = state.eventsContextLength
        eventsPredictionLength = state.eventsPredictionLength
        normaliseControlVariates = state.normaliseControlVariates
        normaliseBlockMode = state.normaliseBlockMode
        normaliseBlockHours = state.normaliseBlockHours
        normaliseDMLCutoffDays = state.normaliseDMLCutoffDays
        normaliseDMLHarmonics = state.normaliseDMLHarmonics
        decomposePermutations = state.decomposePermutations
        rollingSamples = state.rollingSamples
        pdpVariables = state.pdpVariables
        pdpGridPoints = state.pdpGridPoints
        pdpKind = state.pdpKind
        pdpBins = state.pdpBins
        chronosPDPVars = state.chronosPDPVars
        chronosPDPAnchors = state.chronosPDPAnchors
        chronosPDPGrid = state.chronosPDPGrid
        chronosPDPHorizon = state.chronosPDPHorizon
        chronosPDPRange = state.chronosPDPRange
        chronosPDPPastOnly = state.chronosPDPPastOnly
        attentionAnchor = state.attentionAnchor
        attentionHorizon = state.attentionHorizon
        attentionPastOnly = state.attentionPastOnly
        attentionLayers = state.attentionLayers
        uncertaintyModels = state.uncertaintyModels
        uncertaintyBackend = state.uncertaintyBackend
        uncertaintyResample = state.uncertaintyResample
        uncertaintySeed = state.uncertaintySeed
        uncertaintyCores = state.uncertaintyCores
        uncertaintyModelConfig = state.uncertaintyModelConfig
        benchLambda = state.benchLambda
        benchFloorQuantile = state.benchFloorQuantile
        benchSeed = state.benchSeed
        benchEventStartDay = state.benchEventStartDay
        benchEventDurationDays = state.benchEventDurationDays
        benchEventReductionPct = state.benchEventReductionPct
        benchTrendPct = state.benchTrendPct
        benchNoiseSD = state.benchNoiseSD
        benchShuffle = state.benchShuffle
        benchWMKind = state.benchWMKind
        benchWMFamilies = state.benchWMFamilies
        benchWMLambdas = state.benchWMLambdas
        benchWMMethods = state.benchWMMethods
        benchWMDays = state.benchWMDays
        benchWMSamples = state.benchWMSamples
        benchWMNoise = state.benchWMNoise
        benchWMSeed = state.benchWMSeed
        reportTitle = state.reportTitle
        reportFormat = state.reportFormat
        reportEmbedFigure = state.reportEmbedFigure
        scmBackend = state.scmBackend
        scmDonors = state.scmDonors
        scmDateCol = state.scmDateCol
        scmUnitCol = state.scmUnitCol
        scmOutcomeCol = state.scmOutcomeCol
        scmCovariates = state.scmCovariates
        scmResampleVars = state.scmResampleVars
        scmDeweatherMethod = state.scmDeweatherMethod
        scmSpilloverColumn = state.scmSpilloverColumn
        invertDateCol = state.invertDateCol
        invertUnitCol = state.invertUnitCol
        invertValueCol = state.invertValueCol
        invertRegionCols = state.invertRegionCols
        invertSpatialAlpha = state.invertSpatialAlpha
        invertSpatialScaleKm = state.invertSpatialScaleKm
        invertBootstraps = state.invertBootstraps
        invertSeed = state.invertSeed
        clusterSite = state.clusterSite
        clusterMaxClusters = state.clusterMaxClusters
        clusterPoints = state.clusterPoints
        clusterZScale = state.clusterZScale
        clusterTolerance = state.clusterTolerance
        clusterDateCol = state.clusterDateCol
        separabilityNonlinear = state.separabilityNonlinear
        separabilitySeed = state.separabilitySeed
        metFeatureGroup = state.metFeatureGroup
        metFeatureTau = state.metFeatureTau
        metFeatureTempUnit = state.metFeatureTempUnit
        rollingCores = state.rollingCores
        benchStartDate = state.benchStartDate
        benchFrequency = state.benchFrequency
        scmPlaceboPlace = state.scmPlaceboPlace
        scmPlaceboEvery = state.scmPlaceboEvery
        scmPlaceboPath = state.scmPlaceboPath
        scmLatCol = state.scmLatCol
        scmLonCol = state.scmLonCol
        scmConformalPerm = state.scmConformalPerm
        scmPretrendAlpha = state.scmPretrendAlpha
        scmUncertaintyMethod = state.scmUncertaintyMethod
        scmUncertaintyB = state.scmUncertaintyB
        scmSimilarityKeep = state.scmSimilarityKeep
        scmSimilarityMethod = state.scmSimilarityMethod
        scmDonutRadii = state.scmDonutRadii
        scmDonutMinDonors = state.scmDonutMinDonors
        scmScreenMinKm = state.scmScreenMinKm
        scmScreenMaxKm = state.scmScreenMaxKm
        scmScreenSectors = state.scmScreenSectors
        scmScreenNSectors = state.scmScreenNSectors
        scmPrepareMinCoverage = state.scmPrepareMinCoverage
        scmPrepareFreq = state.scmPrepareFreq
        scmHonestMethod = state.scmHonestMethod
        scmHonestCI = state.scmHonestCI
        scmHonestHorizon = state.scmHonestHorizon
        scmHonestGrid = state.scmHonestGrid
        scmStaggeredTreated = state.scmStaggeredTreated
        scmStaggeredCutoffs = state.scmStaggeredCutoffs
        scmStaggeredIncludeNYT = state.scmStaggeredIncludeNYT
        scmStaggeredHorizon = state.scmStaggeredHorizon
        scmStaggeredBackend = state.scmStaggeredBackend
        scmMLBackend = state.scmMLBackend
        scmMLBudget = state.scmMLBudget
        scmBayesDraws = state.scmBayesDraws
        scmPlaceboMinPre = state.scmPlaceboMinPre
        scmConformalRefit = state.scmConformalRefit
        trajPrefix = state.trajPrefix
        trajPhysics = state.trajPhysics
        trajMinHours = state.trajMinHours
        trajRegionFile = state.trajRegionFile
        trajRegionFiles = state.trajRegionFiles
        footprintBLHCoupled = state.footprintBLHCoupled
        footprintDecayHours = state.footprintDecayHours
        footprintScavenging = state.footprintScavenging
        physicsBLHFactor = state.physicsBLHFactor
        physicsMinBLH = state.physicsMinBLH
        physicsFallbackOn = state.physicsFallbackOn
        physicsFallbackHeight = state.physicsFallbackHeight
        physicsHorizons = state.physicsHorizons
        receptorSeries = state.receptorSeries
        receptorValueCol = state.receptorValueCol
        receptorMethod = state.receptorMethod
        receptorGridRes = state.receptorGridRes
        receptorMinCount = state.receptorMinCount
        inversionMatrix = state.inversionMatrix
        inversionSeries = state.inversionSeries
        inversionValueCol = state.inversionValueCol
        inversionAlpha = state.inversionAlpha
        inversionNonNegative = state.inversionNonNegative
        inversionBootstraps = state.inversionBootstraps
        inversionSeed = state.inversionSeed
        inversionWindowDays = state.inversionWindowDays
        inversionStepDays = state.inversionStepDays
        hysplitExec = state.hysplitExec
        hysplitMetDir = state.hysplitMetDir
        hysplitWorkDir = state.hysplitWorkDir
        hysplitFrom = state.hysplitFrom
        hysplitTo = state.hysplitTo
        hysplitStepH = state.hysplitStepH
        hysplitLat = state.hysplitLat
        hysplitLon = state.hysplitLon
        hysplitHeight = state.hysplitHeight
        hysplitHoursBack = state.hysplitHoursBack
        hysplitWorkers = state.hysplitWorkers
        hysplitMinHours = state.hysplitMinHours
        hysplitSiteList = state.hysplitSiteList
        hysplitHeights = state.hysplitHeights
        hysplitDiagPressure = state.hysplitDiagPressure
        hysplitDiagRainfall = state.hysplitDiagRainfall
        hysplitDiagBLH = state.hysplitDiagBLH
        hysplitDiagRH = state.hysplitDiagRH
        hysplitDiagTemp = state.hysplitDiagTemp
        gdasOnMissing = state.gdasOnMissing
        imputePath = state.imputePath
        imputeFilled = state.imputeFilled
        screenPath = state.screenPath
        lagSummaryPath = state.lagSummaryPath
        clusterSummaryPath = state.clusterSummaryPath
        clusterCentroidsPath = state.clusterCentroidsPath
        clusterLabelsPath = state.clusterLabelsPath
        clusterTSVPath = state.clusterTSVPath
        backtestPath = state.backtestPath
        backtestSummary = state.backtestSummary
        backtestPredictionsPath = state.backtestPredictionsPath
        figurePath = state.figurePath
        figureReport = state.figureReport
        scmPath = state.scmPath
        scmAllSummaryPath = state.scmAllSummaryPath
        scmAllPseudoP = state.scmAllPseudoP
        scmAllRank = state.scmAllRank
        scmAllUnits = state.scmAllUnits
        scmConformalATT = state.scmConformalATT
        scmConformalLow = state.scmConformalLow
        scmConformalHigh = state.scmConformalHigh
        scmConformalP = state.scmConformalP
        scmConformalPost = state.scmConformalPost
        scmEventStudyPath = state.scmEventStudyPath
        scmEventStudyPre = state.scmEventStudyPre
        scmEventStudyPost = state.scmEventStudyPost
        scmPretrendVerdict = state.scmPretrendVerdict
        scmPretrendP = state.scmPretrendP
        scmPretrendDrift = state.scmPretrendDrift
        scmPretrendN = state.scmPretrendN
        scmHonestPath = state.scmHonestPath
        scmHonestPoints = state.scmHonestPoints
        scmHonestATT = state.scmHonestATT
        scmHonestSE = state.scmHonestSE
        scmHonestBreakdownM = state.scmHonestBreakdownM
        scmHonestBreakdownMID = state.scmHonestBreakdownMID
        scmHonestReference = state.scmHonestReference
        scmHonestPre = state.scmHonestPre
        scmHonestPost = state.scmHonestPost
        scmHonestMethodDone = state.scmHonestMethodDone
        scmHonestCIDone = state.scmHonestCIDone
        scmStaggeredPath = state.scmStaggeredPath
        scmStaggeredUnits = state.scmStaggeredUnits
        scmStaggeredEffect = state.scmStaggeredEffect
        scmStaggeredP = state.scmStaggeredP
        scmStaggeredMedian = state.scmStaggeredMedian
        scmStaggeredEventsPath = state.scmStaggeredEventsPath
        scmStaggeredPoints = state.scmStaggeredPoints
        worldModelPath = state.worldModelPath
        worldRolloutPath = state.worldRolloutPath
        worldRolloutSummaryPath = state.worldRolloutSummaryPath
        worldRolloutSpecies = state.worldRolloutSpecies
        worldRolloutSteps = state.worldRolloutSteps
        worldRolloutPrimary = state.worldRolloutPrimary
        worldRolloutMeanDiff = state.worldRolloutMeanDiff
        worldRolloutPct = state.worldRolloutPct
        worldRolloutCertRC = state.worldRolloutCertRC
        worldRolloutCertRho = state.worldRolloutCertRho
        worldRolloutCertReduction = state.worldRolloutCertReduction
        worldRolloutCertReliable = state.worldRolloutCertReliable
        scmLooPath = state.scmLooPath
        scmUncertaintyPath = state.scmUncertaintyPath
        scmUncertaintyMethodDone = state.scmUncertaintyMethodDone
        scmUncertaintyPct = state.scmUncertaintyPct
        scmUncertaintyATT = state.scmUncertaintyATT
        scmUncertaintyPost = state.scmUncertaintyPost
        scmSimilarityPath = state.scmSimilarityPath
        scmSimilarityUnits = state.scmSimilarityUnits
        scmSpatialPath = state.scmSpatialPath
        scmSpatialOffsetKm = state.scmSpatialOffsetKm
        scmSpatialBearing = state.scmSpatialBearing
        scmSpatialFraction = state.scmSpatialFraction
        scmSpatialPlaced = state.scmSpatialPlaced
        scmSpatialMissing = state.scmSpatialMissing
        scmDonutPath = state.scmDonutPath
        scmDonutPoints = state.scmDonutPoints
        scmScreenPath = state.scmScreenPath
        scmScreenKept = state.scmScreenKept
        scmScreenDropped = state.scmScreenDropped
        scmPreparedPath = state.scmPreparedPath
        scmPreparedUnits = state.scmPreparedUnits
        scmPreparedRowsPerUnit = state.scmPreparedRowsPerUnit
        scmPreparedDonorRatio = state.scmPreparedDonorRatio
        trajectoryFeaturesPath = state.trajectoryFeaturesPath
        trajectoryFeaturesRows = state.trajectoryFeaturesRows
        trajectoryFeaturesCount = state.trajectoryFeaturesCount
        receptorGridPath = state.receptorGridPath
        receptorGridMethodDone = state.receptorGridMethodDone
        receptorGridMatched = state.receptorGridMatched
        receptorGridCells = state.receptorGridCells
        footprintPath = state.footprintPath
        footprintTimes = state.footprintTimes
        footprintRegions = state.footprintRegions
        sourceInversionPath = state.sourceInversionPath
        sourceInversionContributionsPath = state.sourceInversionContributionsPath
        sourceInversionRollingPath = state.sourceInversionRollingPath
        sourceInversionIntercept = state.sourceInversionIntercept
        sourceInversionAlpha = state.sourceInversionAlpha
        sourceInversionR2 = state.sourceInversionR2
        sourceInversionRMSE = state.sourceInversionRMSE
        sourceInversionNObs = state.sourceInversionNObs
        sourceInversionTop = state.sourceInversionTop
        sourceInversionTopShare = state.sourceInversionTopShare
        sourceInversionRegionsCount = state.sourceInversionRegionsCount
        hysplitFeaturesPath = state.hysplitFeaturesPath
        hysplitFeaturesRows = state.hysplitFeaturesRows
        hysplitFeaturesCount = state.hysplitFeaturesCount
        hysplitSites = state.hysplitSites
        hysplitTdumps = state.hysplitTdumps
        gdasMissing = state.gdasMissing
        gdasKnown = state.gdasKnown
        gdasHave = state.gdasHave
        benchmarkSeriesPath = state.benchmarkSeriesPath
        benchmarkScoresPath = state.benchmarkScoresPath
        benchWMPath = state.benchWMPath
        benchWMSummaryPath = state.benchWMSummaryPath
        benchWMRows = state.benchWMRows
        benchWMFamiliesDone = state.benchWMFamiliesDone
        benchWMMethodsDone = state.benchWMMethodsDone
        benchWMSweep = state.benchWMSweep
        benchWMBest = state.benchWMBest
        chronosPDPPath = state.chronosPDPPath
        chronosPDPCurves = state.chronosPDPCurves
        chronosPDPVariablesDone = state.chronosPDPVariablesDone
        chronosPDPRows = state.chronosPDPRows
        chronosPDPAnchorsUsed = state.chronosPDPAnchorsUsed
        attentionPath = state.attentionPath
        attentionTimePath = state.attentionTimePath
        attentionSummaryPath = state.attentionSummaryPath
        attentionGroups = state.attentionGroups
        attentionTimeSeries = state.attentionTimeSeries
        attentionTargetShare = state.attentionTargetShare
        attentionCovariateShare = state.attentionCovariateShare
        attentionNLayers = state.attentionNLayers
        attentionContextPatches = state.attentionContextPatches
        attentionOutputPatches = state.attentionOutputPatches
        attentionAnchorUsed = state.attentionAnchorUsed
        embedVectorsPath = state.embedVectorsPath
        embedSilhouettePath = state.embedSilhouettePath
        embedProjectionPath = state.embedProjectionPath
        embedSummaryPath = state.embedSummaryPath
        embedSites = state.embedSites
        embedDims = state.embedDims
        embedKScores = state.embedKScores
        embedContextUsed = state.embedContextUsed
        embedPoints = state.embedPoints
        embedGroups = state.embedGroups
        embedSilhouette = state.embedSilhouette
        stationListPath = state.stationListPath
        stationListRows = state.stationListRows
        stationDataPath = state.stationDataPath
        stationDataRows = state.stationDataRows
        stationDataStations = state.stationDataStations
        stationDataPollutants = state.stationDataPollutants
        dateColumn = state.dateColumn
        configPath = state.configPath

        // The result files the session was showing, through the same readers
        // the finished jobs use (defined in AppModel.swift, where they are
        // private).
        await restoreSessionResults(state)
    }
}

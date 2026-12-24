import Foundation

/// A saved analysis session: working table, step settings, and result file paths.
struct SessionState: Codable, Sendable, Equatable {
    var version = 1, panel: String?, tablePath: String?, sourcePath: String?, exclusionText = "", target = ""
    var covariates: [String] = [], timeVariables: [String] = [], backend = "lightgbm"
    var lightgbm = LightGBMSettings(), flaml = FlamlSettings(), split = SplitSettings(), samples = 100
    var normaliseEngine = "standard", normaliseIntegration = "auto", normaliseStrata = 160, normaliseAnchors = 24, crossfitFolds = 5
    var normaliseAuto = false, normaliseConvergenceMetric = "series", normaliseTolerance = "", normaliseStreak = 0
    var normaliseBatchSize = 100, normaliseMaxSamples = 5000, resampleOverrides: [String: Bool] = [:]
    var poolSource = "record", poolPath: String?, oxO3Column = "", oxNO2Column = "", oxNOColumn = ""
    var oxUnit = "ug_m3", regimePrecursors: [String] = [], pathThermalVars: [String] = [], pathConditionalK = 0
    var pathLogTransform = true, pathDecoupleDirectThermal = false, pathHeatingBase = "", tracerColumn = ""
    var tracerBgMode = "quantile", simexNoisyVar = "", simexNoiseSD = 0.35, simexNoiseMode = "multiplicative"
    var simexExtrap = "quadratic", simexReplicates = 8, simexErrorAutocorr = 0.0, decomposeMethod = "emission"
    var decomposeAttribution = "auto", decomposeGroups = "", decomposeInteractions = false
    var decomposeEngine = "automl", decomposeEstimate = "level", chronosMode = "deweather"
    var chronosEstimate = "level", chronosLogTransform = false, chronosPairing = "auto"
    var chronosPointEstimate = "median", chronosDebiasResidual = false, chronosGateSurprise = false
    var chronosSurpriseTau = 1.0, chronosDraws = 8, chronosDevice = "auto", chronosModelPath: String?
    var finetuneMode = "lora", finetuneSteps = 1000, finetuneOutput: String?, saveEstimatorOutput: String?
    var imputeColumn = "", imputeDirection = "bidirectional", imputeMaxGap = 0, imputeUseMet = true
    var screenMaxValue = 0.0, screenFlatline = 6, screenIQRRule = 0.0, screenMetBounds = true, screenGroup = ""
    var screenNegative = "nan", lagDriver = "", lagMaxLag = 48, lagPrewhiten = true, figureKind = "normalise"
    var figurePreset = "elsevier", figureWidth = 0.0, figureHeight = 0.0, figureFormat = "pdf"
    var rollingWindowDays = 14, rollingStepDays = 7, multiscaleFastDays = 14, multiscaleMesoDays = 90
    var multiscaleSlowDays = 365, multiscaleSamples = 100, benchFamily = "F1_additive", benchDays = 180
    var networkPanelPath: String?, networkDateCol = "", networkUnitCol = "", networkValueCol = ""
    var networkSamples = 60, embedContextLength = 0, embedGroupCol = "", embedKMin = 2, embedKMax = 11
    var embedMetric = "euclidean", embedProjection = "pca", embedSeed = 0, panelPath: String?, treatedUnit = ""
    var cutoff = "", footprintSpecs = "", transportSeries: String?, metHead = "gam", cvFolds = 5, cvGap = 0
    var polarValue = "value", polarWindDirection = "wd", polarWindSpeed = "ws", polarStatistic = "mean"
    var metSite = "", metLat = "", metLon = "", metFrom = "2020-01-01", metTo = "2020-12-31"
    var stationProvider = "uk", stationSource = "aurn", stationCountry = "", stationKey = ""
    var stationPollutants = "PM2.5, NO2, O3", stationCodes = "", stationFrom = "", stationTo = ""
    var stationMet = "openmeteo", runArchive: String?, cycleColumn = "", reportRun: String?
    var assistantProviderId = "", assistantModel = "", assistantEffort = "auto", assistantKey = ""
    var assistantBaseURL = "", language = "en", enginePath = "", backtestHorizon = 0, backtestStride = 0
    var backtestCalibrate = false, backtestCalibrationFrac = 0.5, clusterTdumps = "", clusterMetric = "euclidean"
    var clusterUseRust = false, clusterCount = 0, clusterMinHours = 0, clusterSummarise = true
    var seriesColumn = "normalised", trendSeasonal = "auto", trendSegments = 1, trendBootstrap = 1000
    var trendAggregate = "none", trendScheme = "moving", trendEstimator = "ols", trendBlock = 0, trendSeed = 0
    var eventsMethod = "iqr", eventsK = 3.0, eventsAlpha = 0.01, eventsMinLength = 3, eventsDirection = "both"
    var normalisedPath: String?, latestRun: String?, latestResultRun: String?, runStatisticsPath: String?
    var decompositionPath: String?, decompositionInteractionsPath: String?, eventsPath: String?
    var eventScorePath: String?, reportPath: String?, screenMinValue = 0.0, screenBounds = "", lagMaxAR = 24
    var lagAlpha = 0.05, lagFreq = "", imputeQuantiles = "", imputeCalibrate = false, chronosContextLength = 0
    var chronosPredictionLength = 0, chronosQuantiles = "", chronosSaveBank = false, chronosBankPath: String?
    var finetuneBatchSize = 0, finetuneLearningRate = 0.0, backtestPredictions = false, figureDPI = 0
    var figureTitle = "", figureShowTSV = false, figureShapleyMean = false, figurePanelLetters = false
    var figurePanelStyle = "a", figurePanelBold = true, figurePanelStart = "a", figureFormulas = true
    var figureLegendLoc = "", figureLegendColumns = 0, figureLegendSize = 0.0, figureLegendFrame = "keep"
    var figureLineWidth = 0.0, figureMarkerSize = 0.0, figureTickSize = 0.0, figureTickRotation = ""
    var figureColorbarLoc = "", figureColorbarWidth = 0.0, figureColorbarHeight = 0.0, networkFactors = 1
    var worldTargets = "", worldModelBackend = "separable", worldModelSamples = 0, worldModelMethod = "auto"
    var worldModelInteractions = false, worldModelUnpaired = false, worldModelBackground = "none"
    var worldModelSeed = 0, worldRolloutStart = "", worldRolloutEnd = "", worldRolloutScenario = ""
    var worldRolloutScale = 1.0, worldRolloutShifts = "", worldRolloutSpeciesScale = "", worldRolloutBoots = 0
    var worldRolloutBlockHours = 24, worldRolloutCarryover = true, chemCutoffDays = 0.0, chemSplits = 0
    var chemLogTransform = false, chemUnpaired = false, chemWritePairs = false, eventsAdaptive = false
    var eventsContextLength = 0, eventsPredictionLength = 0, normaliseControlVariates = false
    var normaliseBlockMode = "independent", normaliseBlockHours = 0, normaliseDMLCutoffDays = 0.0
    var normaliseDMLHarmonics = 0, decomposePermutations = 0, rollingSamples = 100, pdpVariables = ""
    var pdpGridPoints = 50, pdpKind = "pdp", pdpBins = 20, chronosPDPVars = "", chronosPDPAnchors = 8
    var chronosPDPGrid = 25, chronosPDPHorizon = 0, chronosPDPRange = "0.01,0.99", chronosPDPPastOnly = ""
    var attentionAnchor = "", attentionHorizon = 0, attentionPastOnly = "", attentionLayers = "all"
    var uncertaintyModels = 5, uncertaintyBackend = "lightgbm", uncertaintyResample = "", uncertaintySeed = 0
    var uncertaintyCores = 0, uncertaintyModelConfig = "", benchLambda = 0.5, benchFloorQuantile = 0.0
    var benchSeed = 0, benchEventStartDay = 0, benchEventDurationDays = 0, benchEventReductionPct = 0.0
    var benchTrendPct = 0.0, benchNoiseSD = 0.0, benchShuffle = true, benchWMKind = "families"
    var benchWMFamilies = "F1_additive, F2_multiplicative, F3_titration, F4_nonstationary, F5_transport, F6_interaction_dial"
    var benchWMLambdas = "0, 0.25, 0.5, 0.75, 1", benchWMMethods = "raw_linear, log1p_linear, separable_wm"
    var benchWMDays = 45, benchWMSamples = 80, benchWMNoise = 1.2, benchWMSeed = 0, reportTitle = ""
    var reportFormat = "html", reportEmbedFigure = false, scmBackend = "ascm", scmDonors = "", scmDateCol = ""
    var scmUnitCol = "", scmOutcomeCol = "", scmCovariates = "", scmResampleVars = "", scmDeweatherMethod = "dml"
    var scmSpilloverColumn = "", invertDateCol = "", invertUnitCol = "", invertValueCol = "", invertRegionCols = ""
    var invertSpatialAlpha = 0.0, invertSpatialScaleKm = 0.0, invertBootstraps = 0, invertSeed = 0
    var clusterSite = "", clusterMaxClusters = 0, clusterPoints = 0, clusterZScale = 0.0, clusterTolerance = ""
    var clusterDateCol = "", separabilityNonlinear = true, separabilitySeed = 0, metFeatureGroup = ""
    var metFeatureTau = 12.0, metFeatureTempUnit = "auto", rollingCores = 0, benchStartDate = ""
    var benchFrequency = "h", scmPlaceboPlace = "space", scmPlaceboEvery = 7, scmPlaceboPath: String?
    var scmLatCol = "", scmLonCol = "", scmConformalPerm = 1000, scmPretrendAlpha = 0.05
    var scmUncertaintyMethod = "jackknife", scmUncertaintyB = 200, scmSimilarityKeep = 10
    var scmSimilarityMethod = "correlation", scmDonutRadii = "0,25,50,100", scmDonutMinDonors = 3
    var scmScreenMinKm = "", scmScreenMaxKm = "", scmScreenSectors = "", scmScreenNSectors = 8
    var scmPrepareMinCoverage = 0.65, scmPrepareFreq = "D", scmHonestMethod = "relative_magnitude"
    var scmHonestCI = 0.95, scmHonestHorizon = 0, scmHonestGrid = "", scmStaggeredTreated = ""
    var scmStaggeredCutoffs = "", scmStaggeredIncludeNYT = false, scmStaggeredHorizon = 0
    var scmStaggeredBackend = "ascm", scmBayesDraws = 1000
    var scmPlaceboMinPre = 30, scmConformalRefit = false, trajPrefix = "traj_", trajPhysics = true
    var trajMinHours = 0, trajRegionFile: String?, trajRegionFiles = "", footprintBLHCoupled = true
    var footprintDecayHours = "", footprintScavenging = "", physicsBLHFactor = "", physicsMinBLH = ""
    var physicsFallbackOn = true, physicsFallbackHeight = 1500.0, physicsHorizons = false, receptorSeries: String?
    var receptorValueCol = "value", receptorMethod = "wcwt", receptorGridRes = 0.5, receptorMinCount = 1
    var inversionMatrix: String?, inversionSeries: String?, inversionValueCol = "", inversionAlpha = ""
    var inversionNonNegative = true, inversionBootstraps = 0, inversionSeed = 0, inversionWindowDays = ""
    var inversionStepDays = "", hysplitExec: String?, hysplitMetDir: String?, hysplitWorkDir: String?
    var hysplitFrom = "", hysplitTo = "", hysplitStepH = 6, hysplitLat = "", hysplitLon = "", hysplitHeight = 500.0
    var hysplitHoursBack = 72, hysplitWorkers = 1, hysplitMinHours = 0, hysplitSiteList = "", hysplitHeights = ""
    var hysplitDiagPressure = true, hysplitDiagRainfall = true, hysplitDiagBLH = true, hysplitDiagRH = true
    var hysplitDiagTemp = true, gdasOnMissing = "warn", imputePath: String?, imputeFilled = 0, screenPath: String?
    var lagSummaryPath: String?, clusterSummaryPath: String?, clusterCentroidsPath: String?
    var clusterLabelsPath: String?, clusterTSVPath: String?, backtestPath: String?, backtestSummary = ""
    var backtestPredictionsPath: String?, figurePath: String?, figureReport = "", scmPath: String?
    var scmAllSummaryPath: String?, scmAllPseudoP: Double?, scmAllRank: Int?, scmAllUnits = 0
    var scmConformalATT: Double?, scmConformalLow: Double?, scmConformalHigh: Double?, scmConformalP: Double?
    var scmConformalPost = 0, scmEventStudyPath: String?, scmEventStudyPre = 0, scmEventStudyPost = 0
    var scmPretrendVerdict = "", scmPretrendP: Double?, scmPretrendDrift: Double?, scmPretrendN = 0
    var scmHonestPath: String?, scmHonestPoints: [SCMHonestPoint] = [], scmHonestATT: Double?, scmHonestSE: Double?
    var scmHonestBreakdownM: Double?, scmHonestBreakdownMID: Double?, scmHonestReference: Double?, scmHonestPre = 0
    var scmHonestPost = 0, scmHonestMethodDone = "", scmHonestCIDone: Double?, scmStaggeredPath: String?
    var scmStaggeredUnits = 0, scmStaggeredEffect: Double?, scmStaggeredP: Double?, scmStaggeredMedian: Double?
    var scmStaggeredEventsPath: String?, scmStaggeredPoints: [StaggeredEventPoint] = [], worldModelPath: String?
    var worldRolloutPath: String?, worldRolloutSummaryPath: String?, worldRolloutSpecies: [String] = []
    var worldRolloutSteps = 0, worldRolloutPrimary = "", worldRolloutMeanDiff: Double?, worldRolloutPct: Double?
    var worldRolloutCertRC: Double?, worldRolloutCertRho: Double?, worldRolloutCertReduction: Double?
    var worldRolloutCertReliable = false, scmLooPath: String?, scmUncertaintyPath: String?
    var scmUncertaintyMethodDone = "", scmUncertaintyPct: Double?, scmUncertaintyATT: Double?
    var scmUncertaintyPost = 0, scmSimilarityPath: String?, scmSimilarityUnits: [String] = []
    var scmSpatialPath: String?, scmSpatialOffsetKm: Double?, scmSpatialBearing: Double?
    var scmSpatialFraction: Double?, scmSpatialPlaced = 0, scmSpatialMissing = 0, scmDonutPath: String?
    var scmDonutPoints: [SCMDonutPoint] = [], scmScreenPath: String?, scmScreenKept: [String] = []
    var scmScreenDropped: [String] = [], scmPreparedPath: String?, scmPreparedUnits = 0, scmPreparedRowsPerUnit = 0
    var scmPreparedDonorRatio: Double?, trajectoryFeaturesPath: String?, trajectoryFeaturesRows = 0
    var trajectoryFeaturesCount = 0, receptorGridPath: String?, receptorGridMethodDone = ""
    var receptorGridMatched = 0, receptorGridCells = 0, footprintPath: String?, footprintTimes = 0
    var footprintRegions: [String] = [], sourceInversionPath: String?, sourceInversionContributionsPath: String?
    var sourceInversionRollingPath: String?, sourceInversionIntercept: Double?, sourceInversionAlpha: Double?
    var sourceInversionR2: Double?, sourceInversionRMSE: Double?, sourceInversionNObs = 0, sourceInversionTop = ""
    var sourceInversionTopShare: Double?, sourceInversionRegionsCount = 0, hysplitFeaturesPath: String?
    var hysplitFeaturesRows = 0, hysplitFeaturesCount = 0, hysplitSites = 0, hysplitTdumps = 0
    var gdasMissing: [String] = [], gdasKnown = true, gdasHave = 0, benchmarkSeriesPath: String?
    var benchmarkScoresPath: String?, benchWMPath: String?, benchWMSummaryPath: String?, benchWMRows = 0
    var benchWMFamiliesDone: [String] = [], benchWMMethodsDone: [String] = [], benchWMSweep = false
    var benchWMBest: [WorldBenchBest] = [], chronosPDPPath: String?, chronosPDPCurves: [PDPCurve] = []
    var chronosPDPVariablesDone: [String] = [], chronosPDPRows = 0, chronosPDPAnchorsUsed = 0
    var attentionPath: String?, attentionTimePath: String?, attentionSummaryPath: String?
    var attentionGroups: [AttentionShare] = [], attentionTimeSeries: SeriesPayload?, attentionTargetShare: Double?
    var attentionCovariateShare: Double?, attentionNLayers = 0, attentionContextPatches = 0
    var attentionOutputPatches = 0, attentionAnchorUsed = "", embedVectorsPath: String?
    var embedSilhouettePath: String?, embedProjectionPath: String?, embedSummaryPath: String?, embedSites = 0
    var embedDims = 0, embedKScores = 0, embedContextUsed = 0, embedPoints: [EmbedPoint] = []
    var embedGroups: [String] = [], embedSilhouette: SeriesPayload?, stationListPath: String?, stationListRows = 0
    var stationDataPath: String?, stationDataRows = 0, stationDataStations = 0
    var stationDataPollutants: [String] = [], dateColumn = "", configPath = ""
}

private struct AnyKey: CodingKey {
    var stringValue: String
    var intValue: Int? { nil }
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
    init(_ s: String) { self.stringValue = s }
}

private extension KeyedDecodingContainer where K == AnyKey {
    func d<T: Decodable>(_ k: String, _ v: inout T) throws {
        if let x = try decodeIfPresent(T.self, forKey: AnyKey(k)) { v = x }
    }
    func o<T: Decodable>(_ k: String, _ v: inout T?) throws {
        v = try decodeIfPresent(T.self, forKey: AnyKey(k))
    }
}

extension SessionState {
    init(from decoder: Decoder) throws {
        self = SessionState()
        let c = try decoder.container(keyedBy: AnyKey.self)
        try dec0(c); try dec1(c); try dec2(c); try dec3(c); try dec4(c); try dec5(c)
    }

    private mutating func dec0(_ c: KeyedDecodingContainer<AnyKey>) throws {
        try c.d("version", &version); try c.o("panel", &panel); try c.o("tablePath", &tablePath)
        try c.o("sourcePath", &sourcePath); try c.d("exclusionText", &exclusionText); try c.d("target", &target)
        try c.d("covariates", &covariates); try c.d("timeVariables", &timeVariables); try c.d("backend", &backend)
        try c.d("lightgbm", &lightgbm); try c.d("flaml", &flaml); try c.d("split", &split)
        try c.d("samples", &samples); try c.d("normaliseEngine", &normaliseEngine)
        try c.d("normaliseIntegration", &normaliseIntegration); try c.d("normaliseStrata", &normaliseStrata)
        try c.d("normaliseAnchors", &normaliseAnchors)
        try c.d("crossfitFolds", &crossfitFolds); try c.d("normaliseAuto", &normaliseAuto)
        try c.d("normaliseConvergenceMetric", &normaliseConvergenceMetric)
        try c.d("normaliseTolerance", &normaliseTolerance); try c.d("normaliseStreak", &normaliseStreak)
        try c.d("normaliseBatchSize", &normaliseBatchSize); try c.d("normaliseMaxSamples", &normaliseMaxSamples)
        try c.d("resampleOverrides", &resampleOverrides); try c.d("poolSource", &poolSource)
        try c.o("poolPath", &poolPath); try c.d("oxO3Column", &oxO3Column); try c.d("oxNO2Column", &oxNO2Column)
        try c.d("oxNOColumn", &oxNOColumn); try c.d("oxUnit", &oxUnit); try c.d("regimePrecursors", &regimePrecursors)
        try c.d("pathThermalVars", &pathThermalVars); try c.d("pathConditionalK", &pathConditionalK)
        try c.d("pathLogTransform", &pathLogTransform)
        try c.d("pathDecoupleDirectThermal", &pathDecoupleDirectThermal); try c.d("pathHeatingBase", &pathHeatingBase)
        try c.d("tracerColumn", &tracerColumn); try c.d("tracerBgMode", &tracerBgMode)
        try c.d("simexNoisyVar", &simexNoisyVar); try c.d("simexNoiseSD", &simexNoiseSD)
        try c.d("simexNoiseMode", &simexNoiseMode); try c.d("simexExtrap", &simexExtrap)
        try c.d("simexReplicates", &simexReplicates); try c.d("simexErrorAutocorr", &simexErrorAutocorr)
        try c.d("decomposeMethod", &decomposeMethod); try c.d("decomposeAttribution", &decomposeAttribution)
        try c.d("decomposeGroups", &decomposeGroups); try c.d("decomposeInteractions", &decomposeInteractions)
        try c.d("decomposeEngine", &decomposeEngine); try c.d("decomposeEstimate", &decomposeEstimate)
        try c.d("chronosMode", &chronosMode); try c.d("chronosEstimate", &chronosEstimate)
        try c.d("chronosLogTransform", &chronosLogTransform); try c.d("chronosPairing", &chronosPairing)
        try c.d("chronosPointEstimate", &chronosPointEstimate)
        try c.d("chronosDebiasResidual", &chronosDebiasResidual); try c.d("chronosGateSurprise", &chronosGateSurprise)
        try c.d("chronosSurpriseTau", &chronosSurpriseTau); try c.d("chronosDraws", &chronosDraws)
        try c.d("chronosDevice", &chronosDevice); try c.o("chronosModelPath", &chronosModelPath)
        try c.d("finetuneMode", &finetuneMode); try c.d("finetuneSteps", &finetuneSteps)
        try c.o("finetuneOutput", &finetuneOutput); try c.o("saveEstimatorOutput", &saveEstimatorOutput)
        try c.d("imputeColumn", &imputeColumn); try c.d("imputeDirection", &imputeDirection)
        try c.d("imputeMaxGap", &imputeMaxGap); try c.d("imputeUseMet", &imputeUseMet)
        try c.d("screenMaxValue", &screenMaxValue); try c.d("screenFlatline", &screenFlatline)
        try c.d("screenIQRRule", &screenIQRRule); try c.d("screenMetBounds", &screenMetBounds)
        try c.d("screenGroup", &screenGroup); try c.d("screenNegative", &screenNegative)
        try c.d("lagDriver", &lagDriver); try c.d("lagMaxLag", &lagMaxLag); try c.d("lagPrewhiten", &lagPrewhiten)
        try c.d("figureKind", &figureKind); try c.d("figurePreset", &figurePreset)
        try c.d("figureWidth", &figureWidth); try c.d("figureHeight", &figureHeight)
        try c.d("figureFormat", &figureFormat); try c.d("rollingWindowDays", &rollingWindowDays)
        try c.d("rollingStepDays", &rollingStepDays); try c.d("multiscaleFastDays", &multiscaleFastDays)
        try c.d("multiscaleMesoDays", &multiscaleMesoDays); try c.d("multiscaleSlowDays", &multiscaleSlowDays)
        try c.d("multiscaleSamples", &multiscaleSamples); try c.d("benchFamily", &benchFamily)
        try c.d("benchDays", &benchDays); try c.o("networkPanelPath", &networkPanelPath)
        try c.d("networkDateCol", &networkDateCol); try c.d("networkUnitCol", &networkUnitCol)
        try c.d("networkValueCol", &networkValueCol)
    }
    private mutating func dec1(_ c: KeyedDecodingContainer<AnyKey>) throws {
        try c.d("networkSamples", &networkSamples); try c.d("embedContextLength", &embedContextLength)
        try c.d("embedGroupCol", &embedGroupCol); try c.d("embedKMin", &embedKMin); try c.d("embedKMax", &embedKMax)
        try c.d("embedMetric", &embedMetric); try c.d("embedProjection", &embedProjection)
        try c.d("embedSeed", &embedSeed); try c.o("panelPath", &panelPath); try c.d("treatedUnit", &treatedUnit)
        try c.d("cutoff", &cutoff); try c.d("footprintSpecs", &footprintSpecs)
        try c.o("transportSeries", &transportSeries); try c.d("metHead", &metHead); try c.d("cvFolds", &cvFolds)
        try c.d("cvGap", &cvGap); try c.d("polarValue", &polarValue)
        try c.d("polarWindDirection", &polarWindDirection); try c.d("polarWindSpeed", &polarWindSpeed)
        try c.d("polarStatistic", &polarStatistic); try c.d("metSite", &metSite); try c.d("metLat", &metLat)
        try c.d("metLon", &metLon); try c.d("metFrom", &metFrom); try c.d("metTo", &metTo)
        try c.d("stationProvider", &stationProvider); try c.d("stationSource", &stationSource)
        try c.d("stationCountry", &stationCountry); try c.d("stationKey", &stationKey)
        try c.d("stationPollutants", &stationPollutants); try c.d("stationCodes", &stationCodes)
        try c.d("stationFrom", &stationFrom); try c.d("stationTo", &stationTo); try c.d("stationMet", &stationMet)
        try c.o("runArchive", &runArchive); try c.d("cycleColumn", &cycleColumn); try c.o("reportRun", &reportRun)
        try c.d("assistantProviderId", &assistantProviderId); try c.d("assistantModel", &assistantModel)
        try c.d("assistantEffort", &assistantEffort); try c.d("assistantKey", &assistantKey)
        try c.d("assistantBaseURL", &assistantBaseURL); try c.d("language", &language)
        try c.d("enginePath", &enginePath); try c.d("backtestHorizon", &backtestHorizon)
        try c.d("backtestStride", &backtestStride); try c.d("backtestCalibrate", &backtestCalibrate)
        try c.d("backtestCalibrationFrac", &backtestCalibrationFrac); try c.d("clusterTdumps", &clusterTdumps)
        try c.d("clusterMetric", &clusterMetric); try c.d("clusterUseRust", &clusterUseRust)
        try c.d("clusterCount", &clusterCount); try c.d("clusterMinHours", &clusterMinHours)
        try c.d("clusterSummarise", &clusterSummarise); try c.d("seriesColumn", &seriesColumn)
        try c.d("trendSeasonal", &trendSeasonal); try c.d("trendSegments", &trendSegments)
        try c.d("trendBootstrap", &trendBootstrap); try c.d("trendAggregate", &trendAggregate)
        try c.d("trendScheme", &trendScheme); try c.d("trendEstimator", &trendEstimator)
        try c.d("trendBlock", &trendBlock); try c.d("trendSeed", &trendSeed); try c.d("eventsMethod", &eventsMethod)
        try c.d("eventsK", &eventsK); try c.d("eventsAlpha", &eventsAlpha)
        try c.d("eventsMinLength", &eventsMinLength); try c.d("eventsDirection", &eventsDirection)
        try c.o("normalisedPath", &normalisedPath); try c.o("latestRun", &latestRun)
        try c.o("latestResultRun", &latestResultRun); try c.o("runStatisticsPath", &runStatisticsPath)
        try c.o("decompositionPath", &decompositionPath)
        try c.o("decompositionInteractionsPath", &decompositionInteractionsPath); try c.o("eventsPath", &eventsPath)
        try c.o("eventScorePath", &eventScorePath); try c.o("reportPath", &reportPath)
        try c.d("screenMinValue", &screenMinValue); try c.d("screenBounds", &screenBounds)
        try c.d("lagMaxAR", &lagMaxAR); try c.d("lagAlpha", &lagAlpha); try c.d("lagFreq", &lagFreq)
        try c.d("imputeQuantiles", &imputeQuantiles); try c.d("imputeCalibrate", &imputeCalibrate)
        try c.d("chronosContextLength", &chronosContextLength)
        try c.d("chronosPredictionLength", &chronosPredictionLength); try c.d("chronosQuantiles", &chronosQuantiles)
        try c.d("chronosSaveBank", &chronosSaveBank); try c.o("chronosBankPath", &chronosBankPath)
        try c.d("finetuneBatchSize", &finetuneBatchSize); try c.d("finetuneLearningRate", &finetuneLearningRate)
        try c.d("backtestPredictions", &backtestPredictions); try c.d("figureDPI", &figureDPI)
        try c.d("figureTitle", &figureTitle); try c.d("figureShowTSV", &figureShowTSV)
    }
    private mutating func dec2(_ c: KeyedDecodingContainer<AnyKey>) throws {
        try c.d("figureShapleyMean", &figureShapleyMean); try c.d("figurePanelLetters", &figurePanelLetters)
        try c.d("figurePanelStyle", &figurePanelStyle); try c.d("figurePanelBold", &figurePanelBold)
        try c.d("figurePanelStart", &figurePanelStart); try c.d("figureFormulas", &figureFormulas)
        try c.d("figureLegendLoc", &figureLegendLoc); try c.d("figureLegendColumns", &figureLegendColumns)
        try c.d("figureLegendSize", &figureLegendSize); try c.d("figureLegendFrame", &figureLegendFrame)
        try c.d("figureLineWidth", &figureLineWidth); try c.d("figureMarkerSize", &figureMarkerSize)
        try c.d("figureTickSize", &figureTickSize); try c.d("figureTickRotation", &figureTickRotation)
        try c.d("figureColorbarLoc", &figureColorbarLoc); try c.d("figureColorbarWidth", &figureColorbarWidth)
        try c.d("figureColorbarHeight", &figureColorbarHeight); try c.d("networkFactors", &networkFactors)
        try c.d("worldTargets", &worldTargets); try c.d("worldModelBackend", &worldModelBackend)
        try c.d("worldModelSamples", &worldModelSamples); try c.d("worldModelMethod", &worldModelMethod)
        try c.d("worldModelInteractions", &worldModelInteractions); try c.d("worldModelUnpaired", &worldModelUnpaired)
        try c.d("worldModelBackground", &worldModelBackground); try c.d("worldModelSeed", &worldModelSeed)
        try c.d("worldRolloutStart", &worldRolloutStart); try c.d("worldRolloutEnd", &worldRolloutEnd)
        try c.d("worldRolloutScenario", &worldRolloutScenario); try c.d("worldRolloutScale", &worldRolloutScale)
        try c.d("worldRolloutShifts", &worldRolloutShifts)
        try c.d("worldRolloutSpeciesScale", &worldRolloutSpeciesScale)
        try c.d("worldRolloutBoots", &worldRolloutBoots); try c.d("worldRolloutBlockHours", &worldRolloutBlockHours)
        try c.d("worldRolloutCarryover", &worldRolloutCarryover); try c.d("chemCutoffDays", &chemCutoffDays)
        try c.d("chemSplits", &chemSplits); try c.d("chemLogTransform", &chemLogTransform)
        try c.d("chemUnpaired", &chemUnpaired); try c.d("chemWritePairs", &chemWritePairs)
        try c.d("eventsAdaptive", &eventsAdaptive); try c.d("eventsContextLength", &eventsContextLength)
        try c.d("eventsPredictionLength", &eventsPredictionLength)
        try c.d("normaliseControlVariates", &normaliseControlVariates)
        try c.d("normaliseBlockMode", &normaliseBlockMode); try c.d("normaliseBlockHours", &normaliseBlockHours)
        try c.d("normaliseDMLCutoffDays", &normaliseDMLCutoffDays)
        try c.d("normaliseDMLHarmonics", &normaliseDMLHarmonics)
        try c.d("decomposePermutations", &decomposePermutations); try c.d("rollingSamples", &rollingSamples)
        try c.d("pdpVariables", &pdpVariables); try c.d("pdpGridPoints", &pdpGridPoints); try c.d("pdpKind", &pdpKind)
        try c.d("pdpBins", &pdpBins); try c.d("chronosPDPVars", &chronosPDPVars)
        try c.d("chronosPDPAnchors", &chronosPDPAnchors); try c.d("chronosPDPGrid", &chronosPDPGrid)
        try c.d("chronosPDPHorizon", &chronosPDPHorizon); try c.d("chronosPDPRange", &chronosPDPRange)
        try c.d("chronosPDPPastOnly", &chronosPDPPastOnly); try c.d("attentionAnchor", &attentionAnchor)
        try c.d("attentionHorizon", &attentionHorizon); try c.d("attentionPastOnly", &attentionPastOnly)
        try c.d("attentionLayers", &attentionLayers); try c.d("uncertaintyModels", &uncertaintyModels)
        try c.d("uncertaintyBackend", &uncertaintyBackend); try c.d("uncertaintyResample", &uncertaintyResample)
        try c.d("uncertaintySeed", &uncertaintySeed); try c.d("uncertaintyCores", &uncertaintyCores)
        try c.d("uncertaintyModelConfig", &uncertaintyModelConfig); try c.d("benchLambda", &benchLambda)
        try c.d("benchFloorQuantile", &benchFloorQuantile); try c.d("benchSeed", &benchSeed)
        try c.d("benchEventStartDay", &benchEventStartDay); try c.d("benchEventDurationDays", &benchEventDurationDays)
        try c.d("benchEventReductionPct", &benchEventReductionPct); try c.d("benchTrendPct", &benchTrendPct)
        try c.d("benchNoiseSD", &benchNoiseSD); try c.d("benchShuffle", &benchShuffle)
        try c.d("benchWMKind", &benchWMKind); try c.d("benchWMFamilies", &benchWMFamilies)
        try c.d("benchWMLambdas", &benchWMLambdas); try c.d("benchWMMethods", &benchWMMethods)
        try c.d("benchWMDays", &benchWMDays); try c.d("benchWMSamples", &benchWMSamples)
        try c.d("benchWMNoise", &benchWMNoise); try c.d("benchWMSeed", &benchWMSeed)
        try c.d("reportTitle", &reportTitle); try c.d("reportFormat", &reportFormat)
        try c.d("reportEmbedFigure", &reportEmbedFigure); try c.d("scmBackend", &scmBackend)
        try c.d("scmDonors", &scmDonors); try c.d("scmDateCol", &scmDateCol); try c.d("scmUnitCol", &scmUnitCol)
        try c.d("scmOutcomeCol", &scmOutcomeCol)
    }
    private mutating func dec3(_ c: KeyedDecodingContainer<AnyKey>) throws {
        try c.d("scmCovariates", &scmCovariates); try c.d("scmResampleVars", &scmResampleVars)
        try c.d("scmDeweatherMethod", &scmDeweatherMethod); try c.d("scmSpilloverColumn", &scmSpilloverColumn)
        try c.d("invertDateCol", &invertDateCol); try c.d("invertUnitCol", &invertUnitCol)
        try c.d("invertValueCol", &invertValueCol); try c.d("invertRegionCols", &invertRegionCols)
        try c.d("invertSpatialAlpha", &invertSpatialAlpha); try c.d("invertSpatialScaleKm", &invertSpatialScaleKm)
        try c.d("invertBootstraps", &invertBootstraps); try c.d("invertSeed", &invertSeed)
        try c.d("clusterSite", &clusterSite); try c.d("clusterMaxClusters", &clusterMaxClusters)
        try c.d("clusterPoints", &clusterPoints); try c.d("clusterZScale", &clusterZScale)
        try c.d("clusterTolerance", &clusterTolerance); try c.d("clusterDateCol", &clusterDateCol)
        try c.d("separabilityNonlinear", &separabilityNonlinear); try c.d("separabilitySeed", &separabilitySeed)
        try c.d("metFeatureGroup", &metFeatureGroup); try c.d("metFeatureTau", &metFeatureTau)
        try c.d("metFeatureTempUnit", &metFeatureTempUnit); try c.d("rollingCores", &rollingCores)
        try c.d("benchStartDate", &benchStartDate); try c.d("benchFrequency", &benchFrequency)
        try c.d("scmPlaceboPlace", &scmPlaceboPlace); try c.d("scmPlaceboEvery", &scmPlaceboEvery)
        try c.o("scmPlaceboPath", &scmPlaceboPath); try c.d("scmLatCol", &scmLatCol); try c.d("scmLonCol", &scmLonCol)
        try c.d("scmConformalPerm", &scmConformalPerm); try c.d("scmPretrendAlpha", &scmPretrendAlpha)
        try c.d("scmUncertaintyMethod", &scmUncertaintyMethod); try c.d("scmUncertaintyB", &scmUncertaintyB)
        try c.d("scmSimilarityKeep", &scmSimilarityKeep); try c.d("scmSimilarityMethod", &scmSimilarityMethod)
        try c.d("scmDonutRadii", &scmDonutRadii); try c.d("scmDonutMinDonors", &scmDonutMinDonors)
        try c.d("scmScreenMinKm", &scmScreenMinKm); try c.d("scmScreenMaxKm", &scmScreenMaxKm)
        try c.d("scmScreenSectors", &scmScreenSectors); try c.d("scmScreenNSectors", &scmScreenNSectors)
        try c.d("scmPrepareMinCoverage", &scmPrepareMinCoverage); try c.d("scmPrepareFreq", &scmPrepareFreq)
        try c.d("scmHonestMethod", &scmHonestMethod); try c.d("scmHonestCI", &scmHonestCI)
        try c.d("scmHonestHorizon", &scmHonestHorizon); try c.d("scmHonestGrid", &scmHonestGrid)
        try c.d("scmStaggeredTreated", &scmStaggeredTreated); try c.d("scmStaggeredCutoffs", &scmStaggeredCutoffs)
        try c.d("scmStaggeredIncludeNYT", &scmStaggeredIncludeNYT)
        try c.d("scmStaggeredHorizon", &scmStaggeredHorizon); try c.d("scmStaggeredBackend", &scmStaggeredBackend)
        try c.d("scmBayesDraws", &scmBayesDraws); try c.d("scmPlaceboMinPre", &scmPlaceboMinPre)
        try c.d("scmConformalRefit", &scmConformalRefit); try c.d("trajPrefix", &trajPrefix)
        try c.d("trajPhysics", &trajPhysics); try c.d("trajMinHours", &trajMinHours)
        try c.o("trajRegionFile", &trajRegionFile); try c.d("trajRegionFiles", &trajRegionFiles)
        try c.d("footprintBLHCoupled", &footprintBLHCoupled); try c.d("footprintDecayHours", &footprintDecayHours)
        try c.d("footprintScavenging", &footprintScavenging); try c.d("physicsBLHFactor", &physicsBLHFactor)
        try c.d("physicsMinBLH", &physicsMinBLH); try c.d("physicsFallbackOn", &physicsFallbackOn)
        try c.d("physicsFallbackHeight", &physicsFallbackHeight); try c.d("physicsHorizons", &physicsHorizons)
        try c.o("receptorSeries", &receptorSeries); try c.d("receptorValueCol", &receptorValueCol)
        try c.d("receptorMethod", &receptorMethod); try c.d("receptorGridRes", &receptorGridRes)
        try c.d("receptorMinCount", &receptorMinCount); try c.o("inversionMatrix", &inversionMatrix)
        try c.o("inversionSeries", &inversionSeries); try c.d("inversionValueCol", &inversionValueCol)
        try c.d("inversionAlpha", &inversionAlpha); try c.d("inversionNonNegative", &inversionNonNegative)
        try c.d("inversionBootstraps", &inversionBootstraps); try c.d("inversionSeed", &inversionSeed)
        try c.d("inversionWindowDays", &inversionWindowDays); try c.d("inversionStepDays", &inversionStepDays)
        try c.o("hysplitExec", &hysplitExec); try c.o("hysplitMetDir", &hysplitMetDir)
        try c.o("hysplitWorkDir", &hysplitWorkDir); try c.d("hysplitFrom", &hysplitFrom)
        try c.d("hysplitTo", &hysplitTo); try c.d("hysplitStepH", &hysplitStepH); try c.d("hysplitLat", &hysplitLat)
        try c.d("hysplitLon", &hysplitLon); try c.d("hysplitHeight", &hysplitHeight)
    }
    private mutating func dec4(_ c: KeyedDecodingContainer<AnyKey>) throws {
        try c.d("hysplitHoursBack", &hysplitHoursBack); try c.d("hysplitWorkers", &hysplitWorkers)
        try c.d("hysplitMinHours", &hysplitMinHours); try c.d("hysplitSiteList", &hysplitSiteList)
        try c.d("hysplitHeights", &hysplitHeights); try c.d("hysplitDiagPressure", &hysplitDiagPressure)
        try c.d("hysplitDiagRainfall", &hysplitDiagRainfall); try c.d("hysplitDiagBLH", &hysplitDiagBLH)
        try c.d("hysplitDiagRH", &hysplitDiagRH); try c.d("hysplitDiagTemp", &hysplitDiagTemp)
        try c.d("gdasOnMissing", &gdasOnMissing); try c.o("imputePath", &imputePath)
        try c.d("imputeFilled", &imputeFilled); try c.o("screenPath", &screenPath)
        try c.o("lagSummaryPath", &lagSummaryPath); try c.o("clusterSummaryPath", &clusterSummaryPath)
        try c.o("clusterCentroidsPath", &clusterCentroidsPath); try c.o("clusterLabelsPath", &clusterLabelsPath)
        try c.o("clusterTSVPath", &clusterTSVPath); try c.o("backtestPath", &backtestPath)
        try c.d("backtestSummary", &backtestSummary); try c.o("backtestPredictionsPath", &backtestPredictionsPath)
        try c.o("figurePath", &figurePath); try c.d("figureReport", &figureReport); try c.o("scmPath", &scmPath)
        try c.o("scmAllSummaryPath", &scmAllSummaryPath); try c.o("scmAllPseudoP", &scmAllPseudoP)
        try c.o("scmAllRank", &scmAllRank); try c.d("scmAllUnits", &scmAllUnits)
        try c.o("scmConformalATT", &scmConformalATT); try c.o("scmConformalLow", &scmConformalLow)
        try c.o("scmConformalHigh", &scmConformalHigh); try c.o("scmConformalP", &scmConformalP)
        try c.d("scmConformalPost", &scmConformalPost); try c.o("scmEventStudyPath", &scmEventStudyPath)
        try c.d("scmEventStudyPre", &scmEventStudyPre); try c.d("scmEventStudyPost", &scmEventStudyPost)
        try c.d("scmPretrendVerdict", &scmPretrendVerdict); try c.o("scmPretrendP", &scmPretrendP)
        try c.o("scmPretrendDrift", &scmPretrendDrift); try c.d("scmPretrendN", &scmPretrendN)
        try c.o("scmHonestPath", &scmHonestPath); try c.d("scmHonestPoints", &scmHonestPoints)
        try c.o("scmHonestATT", &scmHonestATT); try c.o("scmHonestSE", &scmHonestSE)
        try c.o("scmHonestBreakdownM", &scmHonestBreakdownM); try c.o("scmHonestBreakdownMID", &scmHonestBreakdownMID)
        try c.o("scmHonestReference", &scmHonestReference); try c.d("scmHonestPre", &scmHonestPre)
        try c.d("scmHonestPost", &scmHonestPost); try c.d("scmHonestMethodDone", &scmHonestMethodDone)
        try c.o("scmHonestCIDone", &scmHonestCIDone); try c.o("scmStaggeredPath", &scmStaggeredPath)
        try c.d("scmStaggeredUnits", &scmStaggeredUnits); try c.o("scmStaggeredEffect", &scmStaggeredEffect)
        try c.o("scmStaggeredP", &scmStaggeredP); try c.o("scmStaggeredMedian", &scmStaggeredMedian)
        try c.o("scmStaggeredEventsPath", &scmStaggeredEventsPath); try c.d("scmStaggeredPoints", &scmStaggeredPoints)
        try c.o("worldModelPath", &worldModelPath); try c.o("worldRolloutPath", &worldRolloutPath)
        try c.o("worldRolloutSummaryPath", &worldRolloutSummaryPath)
        try c.d("worldRolloutSpecies", &worldRolloutSpecies); try c.d("worldRolloutSteps", &worldRolloutSteps)
        try c.d("worldRolloutPrimary", &worldRolloutPrimary); try c.o("worldRolloutMeanDiff", &worldRolloutMeanDiff)
        try c.o("worldRolloutPct", &worldRolloutPct); try c.o("worldRolloutCertRC", &worldRolloutCertRC)
        try c.o("worldRolloutCertRho", &worldRolloutCertRho)
        try c.o("worldRolloutCertReduction", &worldRolloutCertReduction)
        try c.d("worldRolloutCertReliable", &worldRolloutCertReliable); try c.o("scmLooPath", &scmLooPath)
        try c.o("scmUncertaintyPath", &scmUncertaintyPath)
        try c.d("scmUncertaintyMethodDone", &scmUncertaintyMethodDone)
        try c.o("scmUncertaintyPct", &scmUncertaintyPct); try c.o("scmUncertaintyATT", &scmUncertaintyATT)
        try c.d("scmUncertaintyPost", &scmUncertaintyPost); try c.o("scmSimilarityPath", &scmSimilarityPath)
        try c.d("scmSimilarityUnits", &scmSimilarityUnits); try c.o("scmSpatialPath", &scmSpatialPath)
        try c.o("scmSpatialOffsetKm", &scmSpatialOffsetKm); try c.o("scmSpatialBearing", &scmSpatialBearing)
        try c.o("scmSpatialFraction", &scmSpatialFraction); try c.d("scmSpatialPlaced", &scmSpatialPlaced)
        try c.d("scmSpatialMissing", &scmSpatialMissing); try c.o("scmDonutPath", &scmDonutPath)
        try c.d("scmDonutPoints", &scmDonutPoints); try c.o("scmScreenPath", &scmScreenPath)
        try c.d("scmScreenKept", &scmScreenKept); try c.d("scmScreenDropped", &scmScreenDropped)
        try c.o("scmPreparedPath", &scmPreparedPath); try c.d("scmPreparedUnits", &scmPreparedUnits)
        try c.d("scmPreparedRowsPerUnit", &scmPreparedRowsPerUnit)
        try c.o("scmPreparedDonorRatio", &scmPreparedDonorRatio)
        try c.o("trajectoryFeaturesPath", &trajectoryFeaturesPath)
    }
    private mutating func dec5(_ c: KeyedDecodingContainer<AnyKey>) throws {
        try c.d("trajectoryFeaturesRows", &trajectoryFeaturesRows)
        try c.d("trajectoryFeaturesCount", &trajectoryFeaturesCount); try c.o("receptorGridPath", &receptorGridPath)
        try c.d("receptorGridMethodDone", &receptorGridMethodDone)
        try c.d("receptorGridMatched", &receptorGridMatched); try c.d("receptorGridCells", &receptorGridCells)
        try c.o("footprintPath", &footprintPath); try c.d("footprintTimes", &footprintTimes)
        try c.d("footprintRegions", &footprintRegions); try c.o("sourceInversionPath", &sourceInversionPath)
        try c.o("sourceInversionContributionsPath", &sourceInversionContributionsPath)
        try c.o("sourceInversionRollingPath", &sourceInversionRollingPath)
        try c.o("sourceInversionIntercept", &sourceInversionIntercept)
        try c.o("sourceInversionAlpha", &sourceInversionAlpha); try c.o("sourceInversionR2", &sourceInversionR2)
        try c.o("sourceInversionRMSE", &sourceInversionRMSE); try c.d("sourceInversionNObs", &sourceInversionNObs)
        try c.d("sourceInversionTop", &sourceInversionTop)
        try c.o("sourceInversionTopShare", &sourceInversionTopShare)
        try c.d("sourceInversionRegionsCount", &sourceInversionRegionsCount)
        try c.o("hysplitFeaturesPath", &hysplitFeaturesPath); try c.d("hysplitFeaturesRows", &hysplitFeaturesRows)
        try c.d("hysplitFeaturesCount", &hysplitFeaturesCount); try c.d("hysplitSites", &hysplitSites)
        try c.d("hysplitTdumps", &hysplitTdumps); try c.d("gdasMissing", &gdasMissing)
        try c.d("gdasKnown", &gdasKnown); try c.d("gdasHave", &gdasHave)
        try c.o("benchmarkSeriesPath", &benchmarkSeriesPath); try c.o("benchmarkScoresPath", &benchmarkScoresPath)
        try c.o("benchWMPath", &benchWMPath); try c.o("benchWMSummaryPath", &benchWMSummaryPath)
        try c.d("benchWMRows", &benchWMRows); try c.d("benchWMFamiliesDone", &benchWMFamiliesDone)
        try c.d("benchWMMethodsDone", &benchWMMethodsDone); try c.d("benchWMSweep", &benchWMSweep)
        try c.d("benchWMBest", &benchWMBest); try c.o("chronosPDPPath", &chronosPDPPath)
        try c.d("chronosPDPCurves", &chronosPDPCurves); try c.d("chronosPDPVariablesDone", &chronosPDPVariablesDone)
        try c.d("chronosPDPRows", &chronosPDPRows); try c.d("chronosPDPAnchorsUsed", &chronosPDPAnchorsUsed)
        try c.o("attentionPath", &attentionPath); try c.o("attentionTimePath", &attentionTimePath)
        try c.o("attentionSummaryPath", &attentionSummaryPath); try c.d("attentionGroups", &attentionGroups)
        try c.o("attentionTimeSeries", &attentionTimeSeries); try c.o("attentionTargetShare", &attentionTargetShare)
        try c.o("attentionCovariateShare", &attentionCovariateShare); try c.d("attentionNLayers", &attentionNLayers)
        try c.d("attentionContextPatches", &attentionContextPatches)
        try c.d("attentionOutputPatches", &attentionOutputPatches)
        try c.d("attentionAnchorUsed", &attentionAnchorUsed); try c.o("embedVectorsPath", &embedVectorsPath)
        try c.o("embedSilhouettePath", &embedSilhouettePath); try c.o("embedProjectionPath", &embedProjectionPath)
        try c.o("embedSummaryPath", &embedSummaryPath); try c.d("embedSites", &embedSites)
        try c.d("embedDims", &embedDims); try c.d("embedKScores", &embedKScores)
        try c.d("embedContextUsed", &embedContextUsed); try c.d("embedPoints", &embedPoints)
        try c.d("embedGroups", &embedGroups); try c.o("embedSilhouette", &embedSilhouette)
        try c.o("stationListPath", &stationListPath); try c.d("stationListRows", &stationListRows)
        try c.o("stationDataPath", &stationDataPath); try c.d("stationDataRows", &stationDataRows)
        try c.d("stationDataStations", &stationDataStations); try c.d("stationDataPollutants", &stationDataPollutants)
        try c.d("dateColumn", &dateColumn); try c.d("configPath", &configPath)
    }
}

extension AppModel {
    static var lastSessionPath: String {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".normet/last_native_session.json").path
    }

    var hasLastSession: Bool { FileManager.default.fileExists(atPath: Self.lastSessionPath) }

    private func sync(_ s: inout SessionState, toModel: Bool) {
        s0(&s, toModel); s1(&s, toModel); s2(&s, toModel); s3(&s, toModel); s4(&s, toModel); s5(&s, toModel)
        if !toModel {
            s.tablePath = tablePath; s.sourcePath = sourcePath; s.imputeColumn = imputeColumn
            s.normalisedPath = normalisedPath; s.latestRun = latestRun; s.latestResultRun = latestResultRun
            s.runStatisticsPath = runStatisticsPath; s.decompositionPath = decompositionPath
            s.decompositionInteractionsPath = decompositionInteractionsPath; s.eventsPath = eventsPath
            s.eventScorePath = eventScorePath; s.reportPath = reportPath
        }
    }

    private func s0(_ s: inout SessionState, _ toModel: Bool) {
        func v<T>(_ a: inout T, _ b: inout T) { if toModel { a = b } else { b = a } }
        func t(_ a: inout Set<String>, _ b: inout [String]) { if toModel { a = Set(b) } else { b = a.sorted() } }
        v(&exclusionText, &s.exclusionText); v(&target, &s.target); t(&covariates, &s.covariates)
        t(&timeVariables, &s.timeVariables); v(&backend, &s.backend); v(&lightgbm, &s.lightgbm); v(&flaml, &s.flaml)
        v(&split, &s.split); v(&samples, &s.samples); v(&normaliseEngine, &s.normaliseEngine)
        v(&normaliseIntegration, &s.normaliseIntegration); v(&normaliseStrata, &s.normaliseStrata)
        v(&normaliseAnchors, &s.normaliseAnchors)
        v(&crossfitFolds, &s.crossfitFolds); v(&normaliseAuto, &s.normaliseAuto)
        v(&normaliseConvergenceMetric, &s.normaliseConvergenceMetric); v(&normaliseTolerance, &s.normaliseTolerance)
        v(&normaliseStreak, &s.normaliseStreak); v(&normaliseBatchSize, &s.normaliseBatchSize)
        v(&normaliseMaxSamples, &s.normaliseMaxSamples); v(&resampleOverrides, &s.resampleOverrides)
        v(&poolSource, &s.poolSource); v(&poolPath, &s.poolPath); v(&oxO3Column, &s.oxO3Column)
        v(&oxNO2Column, &s.oxNO2Column); v(&oxNOColumn, &s.oxNOColumn); v(&oxUnit, &s.oxUnit)
        t(&regimePrecursors, &s.regimePrecursors); t(&pathThermalVars, &s.pathThermalVars)
        v(&pathConditionalK, &s.pathConditionalK); v(&pathLogTransform, &s.pathLogTransform)
        v(&pathDecoupleDirectThermal, &s.pathDecoupleDirectThermal); v(&pathHeatingBase, &s.pathHeatingBase)
        v(&tracerColumn, &s.tracerColumn); v(&tracerBgMode, &s.tracerBgMode); v(&simexNoisyVar, &s.simexNoisyVar)
        v(&simexNoiseSD, &s.simexNoiseSD); v(&simexNoiseMode, &s.simexNoiseMode); v(&simexExtrap, &s.simexExtrap)
        v(&simexReplicates, &s.simexReplicates); v(&simexErrorAutocorr, &s.simexErrorAutocorr)
        v(&decomposeMethod, &s.decomposeMethod); v(&decomposeAttribution, &s.decomposeAttribution)
        v(&decomposeGroups, &s.decomposeGroups); v(&decomposeInteractions, &s.decomposeInteractions)
        v(&decomposeEngine, &s.decomposeEngine); v(&decomposeEstimate, &s.decomposeEstimate)
        v(&chronosMode, &s.chronosMode); v(&chronosEstimate, &s.chronosEstimate)
        v(&chronosLogTransform, &s.chronosLogTransform); v(&chronosPairing, &s.chronosPairing)
        v(&chronosPointEstimate, &s.chronosPointEstimate); v(&chronosDebiasResidual, &s.chronosDebiasResidual)
        v(&chronosGateSurprise, &s.chronosGateSurprise); v(&chronosSurpriseTau, &s.chronosSurpriseTau)
        v(&chronosDraws, &s.chronosDraws); v(&chronosDevice, &s.chronosDevice)
        v(&chronosModelPath, &s.chronosModelPath); v(&finetuneMode, &s.finetuneMode)
        v(&finetuneSteps, &s.finetuneSteps); v(&finetuneOutput, &s.finetuneOutput)
        v(&saveEstimatorOutput, &s.saveEstimatorOutput); v(&imputeDirection, &s.imputeDirection)
        v(&imputeMaxGap, &s.imputeMaxGap); v(&imputeUseMet, &s.imputeUseMet); v(&screenMaxValue, &s.screenMaxValue)
        v(&screenFlatline, &s.screenFlatline); v(&screenIQRRule, &s.screenIQRRule)
        v(&screenMetBounds, &s.screenMetBounds); v(&screenGroup, &s.screenGroup)
        v(&screenNegative, &s.screenNegative); v(&lagDriver, &s.lagDriver); v(&lagMaxLag, &s.lagMaxLag)
        v(&lagPrewhiten, &s.lagPrewhiten); v(&figureKind, &s.figureKind); v(&figurePreset, &s.figurePreset)
        v(&figureWidth, &s.figureWidth); v(&figureHeight, &s.figureHeight); v(&figureFormat, &s.figureFormat)
        v(&rollingWindowDays, &s.rollingWindowDays); v(&rollingStepDays, &s.rollingStepDays)
        v(&multiscaleFastDays, &s.multiscaleFastDays); v(&multiscaleMesoDays, &s.multiscaleMesoDays)
        v(&multiscaleSlowDays, &s.multiscaleSlowDays); v(&multiscaleSamples, &s.multiscaleSamples)
        v(&benchFamily, &s.benchFamily); v(&benchDays, &s.benchDays); v(&networkPanelPath, &s.networkPanelPath)
        v(&networkDateCol, &s.networkDateCol); v(&networkUnitCol, &s.networkUnitCol)
        v(&networkValueCol, &s.networkValueCol); v(&networkSamples, &s.networkSamples)
        v(&embedContextLength, &s.embedContextLength); v(&embedGroupCol, &s.embedGroupCol)
        v(&embedKMin, &s.embedKMin); v(&embedKMax, &s.embedKMax)
    }
    private func s1(_ s: inout SessionState, _ toModel: Bool) {
        func v<T>(_ a: inout T, _ b: inout T) { if toModel { a = b } else { b = a } }
        v(&embedMetric, &s.embedMetric); v(&embedProjection, &s.embedProjection); v(&embedSeed, &s.embedSeed)
        v(&panelPath, &s.panelPath); v(&treatedUnit, &s.treatedUnit); v(&cutoff, &s.cutoff)
        v(&footprintSpecs, &s.footprintSpecs); v(&transportSeries, &s.transportSeries); v(&metHead, &s.metHead)
        v(&cvFolds, &s.cvFolds); v(&cvGap, &s.cvGap); v(&polarValue, &s.polarValue)
        v(&polarWindDirection, &s.polarWindDirection); v(&polarWindSpeed, &s.polarWindSpeed)
        v(&polarStatistic, &s.polarStatistic); v(&metSite, &s.metSite); v(&metLat, &s.metLat); v(&metLon, &s.metLon)
        v(&metFrom, &s.metFrom); v(&metTo, &s.metTo); v(&stationProvider, &s.stationProvider)
        v(&stationSource, &s.stationSource); v(&stationCountry, &s.stationCountry); v(&stationKey, &s.stationKey)
        v(&stationPollutants, &s.stationPollutants); v(&stationCodes, &s.stationCodes)
        v(&stationFrom, &s.stationFrom); v(&stationTo, &s.stationTo); v(&stationMet, &s.stationMet)
        v(&runArchive, &s.runArchive); v(&cycleColumn, &s.cycleColumn); v(&reportRun, &s.reportRun)
        v(&assistantProviderId, &s.assistantProviderId); v(&assistantModel, &s.assistantModel)
        v(&assistantEffort, &s.assistantEffort); v(&assistantKey, &s.assistantKey)
        v(&assistantBaseURL, &s.assistantBaseURL); v(&enginePath, &s.enginePath)
        v(&backtestHorizon, &s.backtestHorizon); v(&backtestStride, &s.backtestStride)
        v(&backtestCalibrate, &s.backtestCalibrate); v(&backtestCalibrationFrac, &s.backtestCalibrationFrac)
        v(&clusterTdumps, &s.clusterTdumps); v(&clusterMetric, &s.clusterMetric)
        v(&clusterUseRust, &s.clusterUseRust); v(&clusterCount, &s.clusterCount)
        v(&clusterMinHours, &s.clusterMinHours); v(&clusterSummarise, &s.clusterSummarise)
        v(&seriesColumn, &s.seriesColumn); v(&trendSeasonal, &s.trendSeasonal); v(&trendSegments, &s.trendSegments)
        v(&trendBootstrap, &s.trendBootstrap); v(&trendAggregate, &s.trendAggregate); v(&trendScheme, &s.trendScheme)
        v(&trendEstimator, &s.trendEstimator); v(&trendBlock, &s.trendBlock); v(&trendSeed, &s.trendSeed)
        v(&eventsMethod, &s.eventsMethod); v(&eventsK, &s.eventsK); v(&eventsAlpha, &s.eventsAlpha)
        v(&eventsMinLength, &s.eventsMinLength); v(&eventsDirection, &s.eventsDirection)
        v(&screenMinValue, &s.screenMinValue); v(&screenBounds, &s.screenBounds); v(&lagMaxAR, &s.lagMaxAR)
        v(&lagAlpha, &s.lagAlpha); v(&lagFreq, &s.lagFreq); v(&imputeQuantiles, &s.imputeQuantiles)
        v(&imputeCalibrate, &s.imputeCalibrate); v(&chronosContextLength, &s.chronosContextLength)
        v(&chronosPredictionLength, &s.chronosPredictionLength); v(&chronosQuantiles, &s.chronosQuantiles)
        v(&chronosSaveBank, &s.chronosSaveBank); v(&chronosBankPath, &s.chronosBankPath)
        v(&finetuneBatchSize, &s.finetuneBatchSize); v(&finetuneLearningRate, &s.finetuneLearningRate)
        v(&backtestPredictions, &s.backtestPredictions); v(&figureDPI, &s.figureDPI); v(&figureTitle, &s.figureTitle)
        v(&figureShowTSV, &s.figureShowTSV); v(&figureShapleyMean, &s.figureShapleyMean)
        v(&figurePanelLetters, &s.figurePanelLetters); v(&figurePanelStyle, &s.figurePanelStyle)
        v(&figurePanelBold, &s.figurePanelBold); v(&figurePanelStart, &s.figurePanelStart)
        v(&figureFormulas, &s.figureFormulas); v(&figureLegendLoc, &s.figureLegendLoc)
        v(&figureLegendColumns, &s.figureLegendColumns); v(&figureLegendSize, &s.figureLegendSize)
        v(&figureLegendFrame, &s.figureLegendFrame); v(&figureLineWidth, &s.figureLineWidth)
        v(&figureMarkerSize, &s.figureMarkerSize); v(&figureTickSize, &s.figureTickSize)
        v(&figureTickRotation, &s.figureTickRotation); v(&figureColorbarLoc, &s.figureColorbarLoc)
    }
    private func s2(_ s: inout SessionState, _ toModel: Bool) {
        func v<T>(_ a: inout T, _ b: inout T) { if toModel { a = b } else { b = a } }
        v(&figureColorbarWidth, &s.figureColorbarWidth); v(&figureColorbarHeight, &s.figureColorbarHeight)
        v(&networkFactors, &s.networkFactors); v(&worldTargets, &s.worldTargets)
        v(&worldModelBackend, &s.worldModelBackend); v(&worldModelSamples, &s.worldModelSamples)
        v(&worldModelMethod, &s.worldModelMethod); v(&worldModelInteractions, &s.worldModelInteractions)
        v(&worldModelUnpaired, &s.worldModelUnpaired); v(&worldModelBackground, &s.worldModelBackground)
        v(&worldModelSeed, &s.worldModelSeed); v(&worldRolloutStart, &s.worldRolloutStart)
        v(&worldRolloutEnd, &s.worldRolloutEnd); v(&worldRolloutScenario, &s.worldRolloutScenario)
        v(&worldRolloutScale, &s.worldRolloutScale); v(&worldRolloutShifts, &s.worldRolloutShifts)
        v(&worldRolloutSpeciesScale, &s.worldRolloutSpeciesScale); v(&worldRolloutBoots, &s.worldRolloutBoots)
        v(&worldRolloutBlockHours, &s.worldRolloutBlockHours); v(&worldRolloutCarryover, &s.worldRolloutCarryover)
        v(&chemCutoffDays, &s.chemCutoffDays); v(&chemSplits, &s.chemSplits)
        v(&chemLogTransform, &s.chemLogTransform); v(&chemUnpaired, &s.chemUnpaired)
        v(&chemWritePairs, &s.chemWritePairs); v(&eventsAdaptive, &s.eventsAdaptive)
        v(&eventsContextLength, &s.eventsContextLength); v(&eventsPredictionLength, &s.eventsPredictionLength)
        v(&normaliseControlVariates, &s.normaliseControlVariates); v(&normaliseBlockMode, &s.normaliseBlockMode)
        v(&normaliseBlockHours, &s.normaliseBlockHours); v(&normaliseDMLCutoffDays, &s.normaliseDMLCutoffDays)
        v(&normaliseDMLHarmonics, &s.normaliseDMLHarmonics); v(&decomposePermutations, &s.decomposePermutations)
        v(&rollingSamples, &s.rollingSamples); v(&pdpVariables, &s.pdpVariables); v(&pdpGridPoints, &s.pdpGridPoints)
        v(&pdpKind, &s.pdpKind); v(&pdpBins, &s.pdpBins); v(&chronosPDPVars, &s.chronosPDPVars)
        v(&chronosPDPAnchors, &s.chronosPDPAnchors); v(&chronosPDPGrid, &s.chronosPDPGrid)
        v(&chronosPDPHorizon, &s.chronosPDPHorizon); v(&chronosPDPRange, &s.chronosPDPRange)
        v(&chronosPDPPastOnly, &s.chronosPDPPastOnly); v(&attentionAnchor, &s.attentionAnchor)
        v(&attentionHorizon, &s.attentionHorizon); v(&attentionPastOnly, &s.attentionPastOnly)
        v(&attentionLayers, &s.attentionLayers); v(&uncertaintyModels, &s.uncertaintyModels)
        v(&uncertaintyBackend, &s.uncertaintyBackend); v(&uncertaintyResample, &s.uncertaintyResample)
        v(&uncertaintySeed, &s.uncertaintySeed); v(&uncertaintyCores, &s.uncertaintyCores)
        v(&uncertaintyModelConfig, &s.uncertaintyModelConfig); v(&benchLambda, &s.benchLambda)
        v(&benchFloorQuantile, &s.benchFloorQuantile); v(&benchSeed, &s.benchSeed)
        v(&benchEventStartDay, &s.benchEventStartDay); v(&benchEventDurationDays, &s.benchEventDurationDays)
        v(&benchEventReductionPct, &s.benchEventReductionPct); v(&benchTrendPct, &s.benchTrendPct)
        v(&benchNoiseSD, &s.benchNoiseSD); v(&benchShuffle, &s.benchShuffle); v(&benchWMKind, &s.benchWMKind)
        v(&benchWMFamilies, &s.benchWMFamilies); v(&benchWMLambdas, &s.benchWMLambdas)
        v(&benchWMMethods, &s.benchWMMethods); v(&benchWMDays, &s.benchWMDays); v(&benchWMSamples, &s.benchWMSamples)
        v(&benchWMNoise, &s.benchWMNoise); v(&benchWMSeed, &s.benchWMSeed); v(&reportTitle, &s.reportTitle)
        v(&reportFormat, &s.reportFormat); v(&reportEmbedFigure, &s.reportEmbedFigure); v(&scmBackend, &s.scmBackend)
        v(&scmDonors, &s.scmDonors); v(&scmDateCol, &s.scmDateCol); v(&scmUnitCol, &s.scmUnitCol)
        v(&scmOutcomeCol, &s.scmOutcomeCol); v(&scmCovariates, &s.scmCovariates)
        v(&scmResampleVars, &s.scmResampleVars); v(&scmDeweatherMethod, &s.scmDeweatherMethod)
        v(&scmSpilloverColumn, &s.scmSpilloverColumn); v(&invertDateCol, &s.invertDateCol)
        v(&invertUnitCol, &s.invertUnitCol); v(&invertValueCol, &s.invertValueCol)
        v(&invertRegionCols, &s.invertRegionCols); v(&invertSpatialAlpha, &s.invertSpatialAlpha)
        v(&invertSpatialScaleKm, &s.invertSpatialScaleKm); v(&invertBootstraps, &s.invertBootstraps)
        v(&invertSeed, &s.invertSeed); v(&clusterSite, &s.clusterSite); v(&clusterMaxClusters, &s.clusterMaxClusters)
        v(&clusterPoints, &s.clusterPoints)
    }
    private func s3(_ s: inout SessionState, _ toModel: Bool) {
        func v<T>(_ a: inout T, _ b: inout T) { if toModel { a = b } else { b = a } }
        v(&clusterZScale, &s.clusterZScale); v(&clusterTolerance, &s.clusterTolerance)
        v(&clusterDateCol, &s.clusterDateCol); v(&separabilityNonlinear, &s.separabilityNonlinear)
        v(&separabilitySeed, &s.separabilitySeed); v(&metFeatureGroup, &s.metFeatureGroup)
        v(&metFeatureTau, &s.metFeatureTau); v(&metFeatureTempUnit, &s.metFeatureTempUnit)
        v(&rollingCores, &s.rollingCores); v(&benchStartDate, &s.benchStartDate)
        v(&benchFrequency, &s.benchFrequency); v(&scmPlaceboPlace, &s.scmPlaceboPlace)
        v(&scmPlaceboEvery, &s.scmPlaceboEvery); v(&scmPlaceboPath, &s.scmPlaceboPath); v(&scmLatCol, &s.scmLatCol)
        v(&scmLonCol, &s.scmLonCol); v(&scmConformalPerm, &s.scmConformalPerm)
        v(&scmPretrendAlpha, &s.scmPretrendAlpha); v(&scmUncertaintyMethod, &s.scmUncertaintyMethod)
        v(&scmUncertaintyB, &s.scmUncertaintyB); v(&scmSimilarityKeep, &s.scmSimilarityKeep)
        v(&scmSimilarityMethod, &s.scmSimilarityMethod); v(&scmDonutRadii, &s.scmDonutRadii)
        v(&scmDonutMinDonors, &s.scmDonutMinDonors); v(&scmScreenMinKm, &s.scmScreenMinKm)
        v(&scmScreenMaxKm, &s.scmScreenMaxKm); v(&scmScreenSectors, &s.scmScreenSectors)
        v(&scmScreenNSectors, &s.scmScreenNSectors); v(&scmPrepareMinCoverage, &s.scmPrepareMinCoverage)
        v(&scmPrepareFreq, &s.scmPrepareFreq); v(&scmHonestMethod, &s.scmHonestMethod)
        v(&scmHonestCI, &s.scmHonestCI); v(&scmHonestHorizon, &s.scmHonestHorizon)
        v(&scmHonestGrid, &s.scmHonestGrid); v(&scmStaggeredTreated, &s.scmStaggeredTreated)
        v(&scmStaggeredCutoffs, &s.scmStaggeredCutoffs); v(&scmStaggeredIncludeNYT, &s.scmStaggeredIncludeNYT)
        v(&scmStaggeredHorizon, &s.scmStaggeredHorizon); v(&scmStaggeredBackend, &s.scmStaggeredBackend)
        v(&scmBayesDraws, &s.scmBayesDraws)
        v(&scmPlaceboMinPre, &s.scmPlaceboMinPre); v(&scmConformalRefit, &s.scmConformalRefit)
        v(&trajPrefix, &s.trajPrefix); v(&trajPhysics, &s.trajPhysics); v(&trajMinHours, &s.trajMinHours)
        v(&trajRegionFile, &s.trajRegionFile); v(&trajRegionFiles, &s.trajRegionFiles)
        v(&footprintBLHCoupled, &s.footprintBLHCoupled); v(&footprintDecayHours, &s.footprintDecayHours)
        v(&footprintScavenging, &s.footprintScavenging); v(&physicsBLHFactor, &s.physicsBLHFactor)
        v(&physicsMinBLH, &s.physicsMinBLH); v(&physicsFallbackOn, &s.physicsFallbackOn)
        v(&physicsFallbackHeight, &s.physicsFallbackHeight); v(&physicsHorizons, &s.physicsHorizons)
        v(&receptorSeries, &s.receptorSeries); v(&receptorValueCol, &s.receptorValueCol)
        v(&receptorMethod, &s.receptorMethod); v(&receptorGridRes, &s.receptorGridRes)
        v(&receptorMinCount, &s.receptorMinCount); v(&inversionMatrix, &s.inversionMatrix)
        v(&inversionSeries, &s.inversionSeries); v(&inversionValueCol, &s.inversionValueCol)
        v(&inversionAlpha, &s.inversionAlpha); v(&inversionNonNegative, &s.inversionNonNegative)
        v(&inversionBootstraps, &s.inversionBootstraps); v(&inversionSeed, &s.inversionSeed)
        v(&inversionWindowDays, &s.inversionWindowDays); v(&inversionStepDays, &s.inversionStepDays)
        v(&hysplitExec, &s.hysplitExec); v(&hysplitMetDir, &s.hysplitMetDir); v(&hysplitWorkDir, &s.hysplitWorkDir)
        v(&hysplitFrom, &s.hysplitFrom); v(&hysplitTo, &s.hysplitTo); v(&hysplitStepH, &s.hysplitStepH)
        v(&hysplitLat, &s.hysplitLat); v(&hysplitLon, &s.hysplitLon); v(&hysplitHeight, &s.hysplitHeight)
        v(&hysplitHoursBack, &s.hysplitHoursBack); v(&hysplitWorkers, &s.hysplitWorkers)
        v(&hysplitMinHours, &s.hysplitMinHours); v(&hysplitSiteList, &s.hysplitSiteList)
        v(&hysplitHeights, &s.hysplitHeights); v(&hysplitDiagPressure, &s.hysplitDiagPressure)
        v(&hysplitDiagRainfall, &s.hysplitDiagRainfall); v(&hysplitDiagBLH, &s.hysplitDiagBLH)
        v(&hysplitDiagRH, &s.hysplitDiagRH); v(&hysplitDiagTemp, &s.hysplitDiagTemp)
        v(&gdasOnMissing, &s.gdasOnMissing); v(&imputePath, &s.imputePath); v(&imputeFilled, &s.imputeFilled)
        v(&screenPath, &s.screenPath); v(&lagSummaryPath, &s.lagSummaryPath)
    }
    private func s4(_ s: inout SessionState, _ toModel: Bool) {
        func v<T>(_ a: inout T, _ b: inout T) { if toModel { a = b } else { b = a } }
        v(&clusterSummaryPath, &s.clusterSummaryPath); v(&clusterCentroidsPath, &s.clusterCentroidsPath)
        v(&clusterLabelsPath, &s.clusterLabelsPath); v(&clusterTSVPath, &s.clusterTSVPath)
        v(&backtestPath, &s.backtestPath); v(&backtestSummary, &s.backtestSummary)
        v(&backtestPredictionsPath, &s.backtestPredictionsPath); v(&figurePath, &s.figurePath)
        v(&figureReport, &s.figureReport); v(&scmPath, &s.scmPath); v(&scmAllSummaryPath, &s.scmAllSummaryPath)
        v(&scmAllPseudoP, &s.scmAllPseudoP); v(&scmAllRank, &s.scmAllRank); v(&scmAllUnits, &s.scmAllUnits)
        v(&scmConformalATT, &s.scmConformalATT); v(&scmConformalLow, &s.scmConformalLow)
        v(&scmConformalHigh, &s.scmConformalHigh); v(&scmConformalP, &s.scmConformalP)
        v(&scmConformalPost, &s.scmConformalPost); v(&scmEventStudyPath, &s.scmEventStudyPath)
        v(&scmEventStudyPre, &s.scmEventStudyPre); v(&scmEventStudyPost, &s.scmEventStudyPost)
        v(&scmPretrendVerdict, &s.scmPretrendVerdict); v(&scmPretrendP, &s.scmPretrendP)
        v(&scmPretrendDrift, &s.scmPretrendDrift); v(&scmPretrendN, &s.scmPretrendN)
        v(&scmHonestPath, &s.scmHonestPath); v(&scmHonestPoints, &s.scmHonestPoints)
        v(&scmHonestATT, &s.scmHonestATT); v(&scmHonestSE, &s.scmHonestSE)
        v(&scmHonestBreakdownM, &s.scmHonestBreakdownM); v(&scmHonestBreakdownMID, &s.scmHonestBreakdownMID)
        v(&scmHonestReference, &s.scmHonestReference); v(&scmHonestPre, &s.scmHonestPre)
        v(&scmHonestPost, &s.scmHonestPost); v(&scmHonestMethodDone, &s.scmHonestMethodDone)
        v(&scmHonestCIDone, &s.scmHonestCIDone); v(&scmStaggeredPath, &s.scmStaggeredPath)
        v(&scmStaggeredUnits, &s.scmStaggeredUnits); v(&scmStaggeredEffect, &s.scmStaggeredEffect)
        v(&scmStaggeredP, &s.scmStaggeredP); v(&scmStaggeredMedian, &s.scmStaggeredMedian)
        v(&scmStaggeredEventsPath, &s.scmStaggeredEventsPath); v(&scmStaggeredPoints, &s.scmStaggeredPoints)
        v(&worldModelPath, &s.worldModelPath); v(&worldRolloutPath, &s.worldRolloutPath)
        v(&worldRolloutSummaryPath, &s.worldRolloutSummaryPath); v(&worldRolloutSpecies, &s.worldRolloutSpecies)
        v(&worldRolloutSteps, &s.worldRolloutSteps); v(&worldRolloutPrimary, &s.worldRolloutPrimary)
        v(&worldRolloutMeanDiff, &s.worldRolloutMeanDiff); v(&worldRolloutPct, &s.worldRolloutPct)
        v(&worldRolloutCertRC, &s.worldRolloutCertRC); v(&worldRolloutCertRho, &s.worldRolloutCertRho)
        v(&worldRolloutCertReduction, &s.worldRolloutCertReduction)
        v(&worldRolloutCertReliable, &s.worldRolloutCertReliable); v(&scmLooPath, &s.scmLooPath)
        v(&scmUncertaintyPath, &s.scmUncertaintyPath); v(&scmUncertaintyMethodDone, &s.scmUncertaintyMethodDone)
        v(&scmUncertaintyPct, &s.scmUncertaintyPct); v(&scmUncertaintyATT, &s.scmUncertaintyATT)
        v(&scmUncertaintyPost, &s.scmUncertaintyPost); v(&scmSimilarityPath, &s.scmSimilarityPath)
        v(&scmSimilarityUnits, &s.scmSimilarityUnits); v(&scmSpatialPath, &s.scmSpatialPath)
        v(&scmSpatialOffsetKm, &s.scmSpatialOffsetKm); v(&scmSpatialBearing, &s.scmSpatialBearing)
        v(&scmSpatialFraction, &s.scmSpatialFraction); v(&scmSpatialPlaced, &s.scmSpatialPlaced)
        v(&scmSpatialMissing, &s.scmSpatialMissing); v(&scmDonutPath, &s.scmDonutPath)
        v(&scmDonutPoints, &s.scmDonutPoints); v(&scmScreenPath, &s.scmScreenPath)
        v(&scmScreenKept, &s.scmScreenKept); v(&scmScreenDropped, &s.scmScreenDropped)
        v(&scmPreparedPath, &s.scmPreparedPath); v(&scmPreparedUnits, &s.scmPreparedUnits)
        v(&scmPreparedRowsPerUnit, &s.scmPreparedRowsPerUnit); v(&scmPreparedDonorRatio, &s.scmPreparedDonorRatio)
        v(&trajectoryFeaturesPath, &s.trajectoryFeaturesPath); v(&trajectoryFeaturesRows, &s.trajectoryFeaturesRows)
        v(&trajectoryFeaturesCount, &s.trajectoryFeaturesCount); v(&receptorGridPath, &s.receptorGridPath)
        v(&receptorGridMethodDone, &s.receptorGridMethodDone); v(&receptorGridMatched, &s.receptorGridMatched)
        v(&receptorGridCells, &s.receptorGridCells); v(&footprintPath, &s.footprintPath)
        v(&footprintTimes, &s.footprintTimes); v(&footprintRegions, &s.footprintRegions)
        v(&sourceInversionPath, &s.sourceInversionPath)
        v(&sourceInversionContributionsPath, &s.sourceInversionContributionsPath)
        v(&sourceInversionRollingPath, &s.sourceInversionRollingPath)
        v(&sourceInversionIntercept, &s.sourceInversionIntercept); v(&sourceInversionAlpha, &s.sourceInversionAlpha)
        v(&sourceInversionR2, &s.sourceInversionR2)
    }
    private func s5(_ s: inout SessionState, _ toModel: Bool) {
        func v<T>(_ a: inout T, _ b: inout T) { if toModel { a = b } else { b = a } }
        v(&sourceInversionRMSE, &s.sourceInversionRMSE); v(&sourceInversionNObs, &s.sourceInversionNObs)
        v(&sourceInversionTop, &s.sourceInversionTop); v(&sourceInversionTopShare, &s.sourceInversionTopShare)
        v(&sourceInversionRegionsCount, &s.sourceInversionRegionsCount)
        v(&hysplitFeaturesPath, &s.hysplitFeaturesPath); v(&hysplitFeaturesRows, &s.hysplitFeaturesRows)
        v(&hysplitFeaturesCount, &s.hysplitFeaturesCount); v(&hysplitSites, &s.hysplitSites)
        v(&hysplitTdumps, &s.hysplitTdumps); v(&gdasMissing, &s.gdasMissing); v(&gdasKnown, &s.gdasKnown)
        v(&gdasHave, &s.gdasHave); v(&benchmarkSeriesPath, &s.benchmarkSeriesPath)
        v(&benchmarkScoresPath, &s.benchmarkScoresPath); v(&benchWMPath, &s.benchWMPath)
        v(&benchWMSummaryPath, &s.benchWMSummaryPath); v(&benchWMRows, &s.benchWMRows)
        v(&benchWMFamiliesDone, &s.benchWMFamiliesDone); v(&benchWMMethodsDone, &s.benchWMMethodsDone)
        v(&benchWMSweep, &s.benchWMSweep); v(&benchWMBest, &s.benchWMBest); v(&chronosPDPPath, &s.chronosPDPPath)
        v(&chronosPDPCurves, &s.chronosPDPCurves); v(&chronosPDPVariablesDone, &s.chronosPDPVariablesDone)
        v(&chronosPDPRows, &s.chronosPDPRows); v(&chronosPDPAnchorsUsed, &s.chronosPDPAnchorsUsed)
        v(&attentionPath, &s.attentionPath); v(&attentionTimePath, &s.attentionTimePath)
        v(&attentionSummaryPath, &s.attentionSummaryPath); v(&attentionGroups, &s.attentionGroups)
        v(&attentionTimeSeries, &s.attentionTimeSeries); v(&attentionTargetShare, &s.attentionTargetShare)
        v(&attentionCovariateShare, &s.attentionCovariateShare); v(&attentionNLayers, &s.attentionNLayers)
        v(&attentionContextPatches, &s.attentionContextPatches); v(&attentionOutputPatches, &s.attentionOutputPatches)
        v(&attentionAnchorUsed, &s.attentionAnchorUsed); v(&embedVectorsPath, &s.embedVectorsPath)
        v(&embedSilhouettePath, &s.embedSilhouettePath); v(&embedProjectionPath, &s.embedProjectionPath)
        v(&embedSummaryPath, &s.embedSummaryPath); v(&embedSites, &s.embedSites); v(&embedDims, &s.embedDims)
        v(&embedKScores, &s.embedKScores); v(&embedContextUsed, &s.embedContextUsed); v(&embedPoints, &s.embedPoints)
        v(&embedGroups, &s.embedGroups); v(&embedSilhouette, &s.embedSilhouette)
        v(&stationListPath, &s.stationListPath); v(&stationListRows, &s.stationListRows)
        v(&stationDataPath, &s.stationDataPath); v(&stationDataRows, &s.stationDataRows)
        v(&stationDataStations, &s.stationDataStations); v(&stationDataPollutants, &s.stationDataPollutants)
        v(&dateColumn, &s.dateColumn); v(&configPath, &s.configPath)
    }

    func sessionState() -> SessionState {
        var state = SessionState()
        sync(&state, toModel: false)
        state.panel = panel?.rawValue; state.language = language.rawValue
        return state
    }

    func saveSession(to path: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(sessionState()).write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    func loadSession(from path: String) async {
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            await applySession(try JSONDecoder().decode(SessionState.self, from: data))
        } catch {
            errorText = language.text(
                "The session could not be read: \(error.localizedDescription)",
                "无法读取会话：\(error.localizedDescription)")
        }
    }

    func reopenLastSession() async {
        guard hasLastSession else {
            errorText = language.text(
                "No session has been kept yet: one is after each step that finishes.",
                "还没有保存过会话：每个步骤完成后会自动保存。")
            return
        }
        await loadSession(from: Self.lastSessionPath)
    }

    func autosaveSession() {
        guard tablePath != nil else { return }
        let state = sessionState(); let path = Self.lastSessionPath
        Task.detached(priority: .utility) {
            let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
            guard let data = try? encoder.encode(state) else { return }
            try? data.write(to: URL(fileURLWithPath: path), options: .atomic)
        }
    }

    private func applySession(_ state: SessionState) async {
        let exists = { (p: String) in FileManager.default.fileExists(atPath: p) }
        guard let path = state.tablePath else {
            errorText = language.text("The session names no table.", "会话中没有表格。"); return
        }
        guard exists(path) else {
            errorText = language.text("The session's table is gone: \(path)", "会话的表格已不存在：\(path)"); return
        }
        await load(path: path)
        var copy = state; sync(&copy, toModel: true)
        // A session saved by an older version can name a method that no longer exists.
        if !Self.eventsMethods.contains(eventsMethod) { eventsMethod = "iqr" }
        if !Self.scmBackends.contains(scmBackend) { scmBackend = "ascm" }
        if !["correlation", "embedding"].contains(scmSimilarityMethod) { scmSimilarityMethod = "correlation" }
        sourcePath = state.sourcePath ?? path
        if state.poolSource == "custom", let savedPool = state.poolPath, exists(savedPool) {
            await choosePool(savedPool)
        }
        if let saved = table?.numericFields.first(where: { $0.name == state.imputeColumn })?.name {
            imputeColumn = saved
        }
        assistantChat.adoptSessionChoice(
            providerID: state.assistantProviderId, model: state.assistantModel, baseURL: state.assistantBaseURL)
        language = Language(rawValue: state.language) ?? .english
        if let raw = state.panel, let restored = Panel(rawValue: raw) { panel = restored }
        if let normalised = state.normalisedPath, exists(normalised) { await readResult(normalised) }
        if let run = state.latestRun, exists(run) {
            trained = TrainedModel(runPath: run, settings: fitSettings, tableRevision: tableRevision)
            latestRun = run; latestResultRun = state.latestResultRun
            if let stats = state.runStatisticsPath, exists(stats) {
                runStatisticsPath = stats; await readStatistics(stats)
            }
        }
        if let dec = state.decompositionPath, exists(dec) { await readDecomposition(dec) }
        if let inter = state.decompositionInteractionsPath, exists(inter) { decompositionInteractionsPath = inter }
        if let ev = state.eventsPath, exists(ev) { await readEvents(ev) }
        if let rep = state.reportPath, exists(rep) { reportPath = rep }
        await restoreSessionResults(state)
    }
}

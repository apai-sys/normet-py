import Foundation
import Testing

@testable import Normet

/// What "Save Session" writes and "Open Session" reads back.
@MainActor
@Suite("session")
struct SessionTests {
    @Test func a_session_round_trips_through_json() throws {
        var state = SessionState()
        state.panel = "normalise"
        state.tablePath = "/data/air.csv"
        state.target = "NO2"
        state.covariates = ["t2m", "ws"]
        state.timeVariables = ["hour"]
        state.backend = "world-model"
        state.lightgbm = LightGBMSettings(trials: 7, folds: 4)
        state.flaml = FlamlSettings(trials: 12, estimators: ["rf"])
        state.normaliseEngine = "ox"
        state.normaliseIntegration = "fast"
        state.normaliseStrata = 64
        state.normaliseAnchors = 8
        state.crossfitFolds = 3
        state.normaliseAuto = true
        state.normaliseConvergenceMetric = "global"
        state.normaliseTolerance = "1%"
        state.normaliseStreak = 4
        state.normaliseBatchSize = 20
        state.normaliseMaxSamples = 200
        state.resampleOverrides = ["ws": false]
        state.poolSource = "dataset"
        state.poolPath = "/data/pool.csv"
        state.oxO3Column = "O3"
        state.regimePrecursors = ["ws", "t2m"]
        state.decomposeAttribution = "shapley"
        state.decomposeGroups = "Wind=ws"
        state.decomposeInteractions = true
        state.chronosMode = "icn"
        state.chronosModelPath = "/adapters/base"
        state.finetuneMode = "full"
        state.finetuneSteps = 250
        state.finetuneOutput = "/adapters/site"
        state.saveEstimatorOutput = "/adapters/saved"
        state.imputeColumn = "PM2.5"
        state.imputeDirection = "forward"
        state.imputeMaxGap = 48
        state.imputeUseMet = false
        state.screenMaxValue = 500
        state.screenFlatline = 12
        state.screenIQRRule = 3
        state.screenMetBounds = false
        state.screenGroup = "ID"
        state.screenNegative = "clip"
        state.lagDriver = "temp"
        state.lagMaxLag = 24
        state.lagPrewhiten = false
        state.figureKind = "clusters"
        state.figurePreset = "nature"
        state.figureWidth = 89
        state.figureFormat = "svg"
        state.rollingWindowDays = 21
        state.rollingStepDays = 3
        state.multiscaleMesoDays = 60
        state.benchFamily = "F6_interaction"
        state.benchDays = 365
        state.networkPanelPath = "/data/panel.csv"
        state.networkDateCol = "day"
        state.networkUnitCol = "site"
        state.networkValueCol = "pm"
        state.networkSamples = 24
        state.panelPath = "/data/panel.csv"
        state.treatedUnit = "MY1"
        state.cutoff = "2019-04-01"
        state.footprintSpecs = "MY1=/data/fp1.csv"
        state.transportSeries = "/data/series.csv"
        state.metHead = "linear"
        state.cvFolds = 7
        state.cvGap = 3
        state.polarValue = "NO2"
        state.polarStatistic = "p95"
        state.metSite = "Manchester"
        state.metFrom = "2021-01-01"
        state.stationProvider = "eea"
        state.stationSource = "aqe"
        state.stationCountry = "DE"
        state.stationKey = "secret"
        state.stationPollutants = "PM10, NO2"
        state.stationCodes = "DE0001"
        state.stationFrom = "2020-01-01"
        state.stationTo = "2020-12-31"
        state.stationMet = "cds"
        state.runArchive = "/runs/archive.joblib"
        state.cycleColumn = "NO2"
        state.reportRun = "/runs/archive.joblib"
        state.assistantProviderId = "openai"
        state.assistantModel = "gpt"
        state.language = "zh"
        state.enginePath = "/repo"
        state.dateColumn = "timestamp"
        state.configPath = "/runs/run.yaml"
        state.backtestHorizon = 72
        state.backtestStride = 24
        state.backtestCalibrate = true
        state.backtestCalibrationFrac = 0.6
        state.clusterTdumps = "/data/tdump_*"
        state.clusterMetric = "angle"
        state.clusterUseRust = true
        state.clusterCount = 4
        state.clusterMinHours = 48
        state.clusterSummarise = false
        state.trendSegments = 2
        state.trendSeed = 123
        state.eventsMethod = "chronos"
        state.eventScorePath = "/runs/anomaly_scores-abcd1234.csv"
        state.screenMinValue = -5
        state.screenBounds = #"{"NO2":[0,500]}"#
        state.lagMaxAR = 12
        state.lagAlpha = 0.01
        state.lagFreq = "h"
        state.imputeQuantiles = "0.1,0.9"
        state.imputeCalibrate = true
        state.chronosContextLength = 512
        state.chronosQuantiles = "0.1,0.5,0.9"
        state.chronosSaveBank = true
        state.chronosBankPath = "/runs/bank.pkl"
        state.chronosPairing = "rank"
        state.chronosPointEstimate = "quantile_mean"
        state.chronosDebiasResidual = true
        state.finetuneBatchSize = 8
        state.finetuneLearningRate = 0.0002
        state.backtestPredictions = true
        state.figureDPI = 600
        state.figureTitle = "Figure 1"
        state.figureShowTSV = true
        state.figureShapleyMean = true
        state.figurePanelLetters = true
        state.figurePanelStyle = "(A)"
        state.figurePanelBold = false
        state.figurePanelStart = "c"
        state.figureFormulas = false
        state.figureHeight = 120
        state.figureLegendLoc = "lower right"
        state.figureLegendColumns = 2
        state.figureLegendSize = 7
        state.figureLegendFrame = "off"
        state.figureLineWidth = 1.5
        state.figureMarkerSize = 3
        state.figureTickSize = 7
        state.figureTickRotation = "30"
        state.figureColorbarLoc = "bottom"
        state.figureColorbarWidth = 40
        state.figureColorbarHeight = 5
        state.networkFactors = 3
        state.worldTargets = "NO2"
        state.worldModelBackend = "latent"
        state.worldModelSamples = 200
        state.worldModelMethod = "mcmc"
        state.worldModelInteractions = true
        state.worldModelUnpaired = true
        state.worldModelSeed = 7
        state.worldRolloutStart = "2023-01-31"
        state.worldRolloutEnd = "2023-02-05"
        state.worldRolloutScenario = "/runs/scenario.csv"
        state.worldRolloutScale = 0.0
        state.worldRolloutShifts = "ws=*1.2, temp=+2"
        state.worldRolloutSpeciesScale = "NO2=0.8"
        state.worldRolloutBoots = 40
        state.worldRolloutBlockHours = 12
        state.worldRolloutCarryover = false
        state.chemCutoffDays = 30
        state.chemSplits = 4
        state.chemLogTransform = true
        state.chemUnpaired = true
        state.chemWritePairs = true
        state.eventsAdaptive = true
        state.eventsContextLength = 256
        state.eventsPredictionLength = 48
        state.normaliseControlVariates = true
        state.normaliseBlockMode = "markov"
        state.normaliseBlockHours = 48
        state.normaliseDMLCutoffDays = 30
        state.normaliseDMLHarmonics = 2
        state.decomposePermutations = 50
        state.rollingSamples = 50
        state.pdpVariables = "temp,ws"
        state.pdpGridPoints = 80
        state.pdpKind = "ale"
        state.pdpBins = 30
        state.chronosPDPVars = "t2m,ws"
        state.chronosPDPAnchors = 4
        state.chronosPDPGrid = 15
        state.chronosPDPHorizon = 36
        state.chronosPDPRange = "0.05,0.95"
        state.chronosPDPPastOnly = "ws"
        state.attentionAnchor = "2023-01-01"
        state.attentionHorizon = 24
        state.attentionPastOnly = "ws"
        state.attentionLayers = "0,1"
        state.embedContextLength = 512
        state.embedGroupCol = "kind"
        state.embedKMin = 2
        state.embedKMax = 6
        state.embedMetric = "cosine"
        state.embedProjection = "umap"
        state.embedSeed = 3
        state.uncertaintyModels = 8
        state.uncertaintyBackend = "flaml"
        state.uncertaintyResample = "ws, temp"
        state.uncertaintySeed = 99
        state.uncertaintyCores = 4
        state.uncertaintyModelConfig = #"{"n_trials": 6}"#
        state.benchLambda = 0.7
        state.benchFloorQuantile = 0.02
        state.benchSeed = 9
        state.benchEventStartDay = 30
        state.benchEventDurationDays = 14
        state.benchEventReductionPct = 20
        state.benchTrendPct = -1.5
        state.benchNoiseSD = 0.8
        state.benchShuffle = false
        state.benchWMKind = "sweep"
        state.benchWMFamilies = "F1_additive"
        state.benchWMLambdas = "0, 0.5"
        state.benchWMMethods = "raw_linear"
        state.benchWMDays = 60
        state.benchWMSamples = 120
        state.benchWMNoise = 0.8
        state.benchWMSeed = 9
        state.reportTitle = "Supplementary"
        state.reportFormat = "markdown"
        state.reportEmbedFigure = true
        state.scmBackend = "deweathered"
        state.scmDonors = "SH,SZ"
        state.scmDateCol = "day"
        state.scmUnitCol = "city"
        state.scmOutcomeCol = "pm25"
        state.scmCovariates = "ws,temp"
        state.scmResampleVars = "ws"
        state.scmDeweatherMethod = "crossfit"
        state.scmSpilloverColumn = "exposure"
        state.invertDateCol = "time"
        state.invertUnitCol = "site"
        state.invertValueCol = "conc"
        state.invertRegionCols = "x,y"
        state.invertSpatialAlpha = 0.3
        state.invertSpatialScaleKm = 250
        state.invertBootstraps = 200
        state.invertSeed = 11
        state.clusterSite = "MY1"
        state.clusterMaxClusters = 8
        state.clusterPoints = 36
        state.clusterZScale = 2.5
        state.clusterTolerance = "30min"
        state.clusterDateCol = "time"
        state.separabilityNonlinear = false
        state.separabilitySeed = 7
        state.metFeatureGroup = "site"
        state.metFeatureTau = 24
        state.metFeatureTempUnit = "K"
        state.rollingCores = 6
        state.benchStartDate = "2024-03-01"
        state.benchFrequency = "30min"
        state.scmPlaceboPlace = "time"
        state.scmPlaceboEvery = 14
        state.scmPlaceboPath = "/runs/scm_placebo_space.csv"
        state.imputePath = "/runs/imputed.csv"
        state.imputeFilled = 119
        state.screenPath = "/runs/screen/cleaned.csv"
        state.lagSummaryPath = "/runs/lag/summary.json"
        state.clusterSummaryPath = "/runs/clusters/cluster_summary.csv"
        state.clusterCentroidsPath = "/runs/clusters/cluster_centroids.csv"
        state.clusterLabelsPath = "/runs/clusters/cluster_labels.csv"
        state.clusterTSVPath = "/runs/clusters/cluster_tsv.csv"
        state.backtestPath = "/runs/backtest_by_lead.csv"
        state.backtestSummary = "[backtest] CRPS=6.7"
        state.backtestPredictionsPath = "/runs/backtest_predictions.csv"
        state.figurePath = "/runs/figure.pdf"
        state.figureReport = "[figure] 4.9 pt"
        state.scmPath = "/runs/scm.csv"
        state.scmAllSummaryPath = "/runs/scm_all_att.csv"
        state.scmAllPseudoP = 0.25
        state.scmAllRank = 1
        state.scmAllUnits = 4
        state.scmLatCol = "lat"
        state.scmLonCol = "lon"
        state.scmConformalPerm = 500
        state.scmPretrendAlpha = 0.01
        state.scmUncertaintyMethod = "bootstrap"
        state.scmUncertaintyB = 300
        state.scmSimilarityKeep = 5
        state.scmSimilarityMethod = "jepa"
        state.scmDonutRadii = "0,30"
        state.scmDonutMinDonors = 4
        state.scmScreenMinKm = "5"
        state.scmScreenMaxKm = "120"
        state.scmScreenSectors = "N,NE"
        state.scmScreenNSectors = 6
        state.scmPrepareMinCoverage = 0.8
        state.scmPrepareFreq = "W"
        state.scmHonestMethod = "smoothness"
        state.scmHonestCI = 0.9
        state.scmHonestHorizon = 30
        state.scmHonestGrid = "0,0.5"
        state.scmStaggeredTreated = "T1,T2"
        state.scmStaggeredCutoffs = "T1=2023-03-02,T2=2023-04-01"
        state.scmStaggeredIncludeNYT = true
        state.scmStaggeredHorizon = 20
        state.scmStaggeredBackend = "sdid"
        state.scmMLBackend = "lightgbm"
        state.scmMLBudget = 50
        state.scmBayesDraws = 400
        state.scmPlaceboMinPre = 45
        state.scmConformalRefit = true
        state.scmConformalATT = -3.1
        state.scmConformalLow = -3.4
        state.scmConformalHigh = -2.8
        state.scmConformalP = 0.001
        state.scmConformalPost = 154
        state.scmEventStudyPath = "/runs/scm_event_study.csv"
        state.scmEventStudyPre = 212
        state.scmEventStudyPost = 154
        state.scmPretrendVerdict = "ok: no significant pre-trend (p=0.886, drift=0.91)"
        state.scmPretrendP = 0.886
        state.scmPretrendDrift = 0.91
        state.scmPretrendN = 212
        state.scmLooPath = "/runs/scm_loo.csv"
        state.scmUncertaintyPath = "/runs/scm_uncertainty_jackknife.csv"
        state.scmUncertaintyMethodDone = "jackknife"
        state.scmUncertaintyPct = 82.0
        state.scmUncertaintyATT = -3.0
        state.scmUncertaintyPost = 154
        state.scmSimilarityPath = "/runs/scm_donor_similarity.csv"
        state.scmSimilarityUnits = ["D", "B", "C"]
        state.scmSpatialPath = "/runs/scm_donor_layout.csv"
        state.scmSpatialOffsetKm = 12.0
        state.scmSpatialBearing = 45.0
        state.scmSpatialFraction = 0.375
        state.scmSpatialPlaced = 3
        state.scmSpatialMissing = 0
        state.scmDonutPath = "/runs/scm_donut_sensitivity.csv"
        state.scmDonutPoints = [
            SCMDonutPoint(
                spec: "all", radiusKm: 0, att: -3.0, nDonors: 3, nDropped: 0),
            SCMDonutPoint(
                spec: "donut>=25km", radiusKm: 25, att: -2.6, nDonors: 2, nDropped: 1),
        ]
        state.scmHonestPath = "/runs/scm_honest_did.csv"
        state.scmHonestPoints = [
            SCMHonestPoint(
                m: 0, idLow: -3.2, idHigh: -3.0, ciLow: -3.3, ciHigh: -2.9,
                containsZeroID: false, containsZeroCI: false),
            SCMHonestPoint(
                m: 1, idLow: -4.5, idHigh: -2.0, ciLow: -4.8, ciHigh: -1.7,
                containsZeroID: false, containsZeroCI: true),
        ]
        state.scmHonestATT = -3.1
        state.scmHonestSE = 0.08
        state.scmHonestBreakdownM = 0.9
        state.scmHonestBreakdownMID = 1.2
        state.scmHonestReference = 0.35
        state.scmHonestPre = 212
        state.scmHonestPost = 154
        state.scmHonestMethodDone = "relative_magnitude"
        state.scmHonestCIDone = 0.95
        state.scmStaggeredPath = "/runs/scm_staggered.csv"
        state.scmStaggeredUnits = 2
        state.scmStaggeredEffect = -2.0
        state.scmStaggeredP = 0.02
        state.scmStaggeredMedian = -2.1
        state.scmStaggeredEventsPath = "/runs/scm_staggered_events.csv"
        state.scmStaggeredPoints = [
            StaggeredEventPoint(
                eventTime: 0, att: -2.0, ciLow: -2.4, ciHigh: -1.6, pValue: 0.02, nUnits: 2),
            StaggeredEventPoint(
                eventTime: 1, att: -2.1, ciLow: nil, ciHigh: nil, pValue: nil, nUnits: 2),
        ]
        state.worldModelPath = "/runs/world_model.json.gz"
        state.worldRolloutPath = "/runs/world_rollout.csv"
        state.worldRolloutSummaryPath = "/runs/world_rollout_summary.json"
        state.worldRolloutSpecies = ["NO2"]
        state.worldRolloutSteps = 121
        state.worldRolloutPrimary = "NO2"
        state.worldRolloutMeanDiff = 1.5
        state.worldRolloutPct = -13.6
        state.worldRolloutCertRC = 0.05
        state.worldRolloutCertRho = 0.1
        state.worldRolloutCertReduction = 0.66
        state.worldRolloutCertReliable = true
        state.scmScreenPath = "/runs/scm_donor_screen.csv"
        state.scmScreenKept = ["B", "C"]
        state.scmScreenDropped = ["D"]
        state.scmPreparedPath = "/runs/scm_prepared_panel.csv"
        state.scmPreparedUnits = 4
        state.scmPreparedRowsPerUnit = 456
        state.scmPreparedDonorRatio = 0.02
        state.trajPrefix = "tr_"
        state.trajPhysics = false
        state.trajMinHours = 24
        state.trajRegionFile = "/data/regions.geojson"
        state.trajRegionFiles = "belt=/data/belt.geojson"
        state.physicsBLHFactor = "0.5"
        state.physicsMinBLH = "50"
        state.physicsFallbackOn = false
        state.physicsFallbackHeight = 800.0
        state.physicsHorizons = true
        state.receptorSeries = "/data/series.csv"
        state.receptorValueCol = "normalised"
        state.receptorMethod = "wpscf"
        state.receptorGridRes = 1.0
        state.receptorMinCount = 3
        state.hysplitExec = "/opt/hysplit/exec/hyts_std"
        state.hysplitMetDir = "/data/gdas"
        state.hysplitWorkDir = "/runs/hysplit"
        state.hysplitFrom = "2020-01-01"
        state.hysplitTo = "2020-01-07"
        state.hysplitStepH = 12
        state.hysplitLat = "46.9"
        state.hysplitLon = "7.4"
        state.hysplitHeight = 250.0
        state.hysplitHoursBack = 48
        state.hysplitWorkers = 2
        state.hysplitMinHours = 48
        state.hysplitSiteList = "A, 1, 2"
        state.hysplitHeights = "100, 500"
        state.hysplitDiagPressure = false
        state.hysplitDiagTemp = false
        state.gdasOnMissing = "error"
        state.hysplitFeaturesPath = "/runs/hysplit_features.csv"
        state.hysplitFeaturesRows = 14
        state.hysplitFeaturesCount = 24
        state.hysplitSites = 1
        state.hysplitTdumps = 14
        state.gdasMissing = ["gdas1.jan20.w3"]
        state.gdasKnown = true
        state.gdasHave = 2
        state.trajectoryFeaturesPath = "/runs/trajectory_features.csv"
        state.trajectoryFeaturesRows = 120
        state.trajectoryFeaturesCount = 31
        state.receptorGridPath = "/runs/receptor_grid_wpscf.csv"
        state.receptorGridMethodDone = "wpscf"
        state.receptorGridMatched = 118
        state.receptorGridCells = 240
        state.footprintBLHCoupled = false
        state.footprintDecayHours = "18"
        state.footprintScavenging = "0.2"
        state.footprintPath = "/runs/footprint_matrix.csv"
        state.footprintTimes = 72
        state.footprintRegions = ["urban", "rural"]
        state.inversionMatrix = "/runs/footprint_matrix.csv"
        state.inversionSeries = "/runs/site.csv"
        state.inversionValueCol = "normalised"
        state.inversionAlpha = "1,10"
        state.inversionNonNegative = false
        state.inversionBootstraps = 40
        state.inversionSeed = 12
        state.inversionWindowDays = "7"
        state.inversionStepDays = "1"
        state.sourceInversionPath = "/runs/inv/source_inversion_regions.csv"
        state.sourceInversionContributionsPath =
            "/runs/inv/source_inversion_contributions.csv"
        state.sourceInversionRollingPath = "/runs/inv/source_inversion_rolling_beta.csv"
        state.sourceInversionIntercept = 2.5
        state.sourceInversionAlpha = 0.5
        state.sourceInversionR2 = 0.94
        state.sourceInversionRMSE = 1.2
        state.sourceInversionNObs = 96
        state.sourceInversionTop = "urban"
        state.sourceInversionTopShare = 0.6
        state.sourceInversionRegionsCount = 2
        state.benchmarkSeriesPath = "/runs/benchmark/benchmark.csv"
        state.benchmarkScoresPath = "/runs/benchmark/scores.json"
        state.benchWMPath = "/runs/world_benchmark/world_benchmark.csv"
        state.benchWMSummaryPath = "/runs/world_benchmark/world_benchmark_summary.json"
        state.benchWMRows = 6
        state.benchWMFamiliesDone = ["F1_additive", "F2_multiplicative"]
        state.benchWMMethodsDone = ["raw_linear", "separable_wm"]
        state.benchWMSweep = true
        state.benchWMBest = [
            WorldBenchBest(
                group: "F1_additive", family: "F1_additive", method: "separable_wm",
                nrmsePct: 12.5, eventRecoveryPct: 91.0)
        ]
        state.chronosPDPPath = "/runs/pdp/chronos_pdp.csv"
        state.chronosPDPCurves = [
            PDPCurve(
                .object([
                    "variable": .string("t2m"),
                    "x": .array([.double(0), .double(1)]),
                    "mean": .array([.double(1), .double(2)]),
                    "std": .array([.double(0.1), .double(0.1)]),
                ]))!
        ]
        state.chronosPDPVariablesDone = ["t2m"]
        state.chronosPDPRows = 6
        state.chronosPDPAnchorsUsed = 3
        state.attentionPath = "/runs/attention/attention_groups.csv"
        state.attentionTimePath = "/runs/attention/attention_time.csv"
        state.attentionSummaryPath = "/runs/attention/attention_summary.json"
        state.attentionGroups = [
            AttentionShare(
                variable: "PM2.5", role: "target", attention: 7.0, share: 0.7,
                contextAttention: 1.5)
        ]
        state.attentionTimeSeries = SeriesPayload(
            .object([
                "path": .string("/runs/attention/attention_time.csv"),
                "rows": .int(2),
                "shown": .int(2),
                "x": .array([.string("2023-01-01"), .string("2023-01-02")]),
                "columns": .object(["share": .array([.double(0.4), .double(0.6)])]),
            ]))!
        state.attentionTargetShare = 0.7
        state.attentionCovariateShare = 0.3
        state.attentionNLayers = 12
        state.attentionContextPatches = 4
        state.attentionOutputPatches = 2
        state.attentionAnchorUsed = "2023-01-01"
        state.embedVectorsPath = "/runs/embedding/embedding_vectors.csv"
        state.embedSilhouettePath = "/runs/embedding/silhouette_curve.csv"
        state.embedProjectionPath = "/runs/embedding/embedding_projection.csv"
        state.embedSummaryPath = "/runs/embedding/embedding_summary.json"
        state.embedSites = 8
        state.embedDims = 768
        state.embedKScores = 5
        state.embedContextUsed = 512
        state.embedPoints = [
            EmbedPoint(site: "A", x: 0.1, y: -0.2, group: "urban")
        ]
        state.embedGroups = ["urban", "rural"]
        state.embedSilhouette = SeriesPayload(
            .object([
                "path": .string("/runs/embedding/silhouette_curve.csv"),
                "rows": .int(2),
                "shown": .int(2),
                "x": .array([.string("2"), .string("3")]),
                "columns": .object(["silhouette": .array([.double(0.5), .double(0.2)])]),
            ]))!
        state.stationListPath = "/runs/stations/stations-abcd1234.csv"
        state.stationListRows = 42
        state.stationDataPath = "/runs/stations/station_data-abcd1234.csv"
        state.stationDataRows = 8760
        state.stationDataStations = 2
        state.stationDataPollutants = ["PM2.5", "NO2"]
        state.latestRun = "/runs/train.joblib"
        state.decompositionPath = "/runs/decomposition.csv"
        state.decompositionInteractionsPath = "/runs/interactions.csv"
        state.reportPath = "/runs/report.html"

        let data = try JSONEncoder().encode(state)
        let back = try JSONDecoder().decode(SessionState.self, from: data)
        #expect(back == state)

        let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(json["version"] as? Int == 1)
        #expect(json["figureShapleyMean"] as? Bool == true)
        #expect(json["figurePanelLetters"] as? Bool == true)
        #expect(json["figurePanelStyle"] as? String == "(A)")
        #expect(json["figurePanelBold"] as? Bool == false)
        #expect(json["figurePanelStart"] as? String == "c")
        #expect(json["figureFormulas"] as? Bool == false)
        #expect(json["figureHeight"] as? Double == 120)
        #expect(json["figureLegendLoc"] as? String == "lower right")
        #expect(json["figureLegendColumns"] as? Int == 2)
        #expect(json["figureLegendSize"] as? Double == 7)
        #expect(json["figureLegendFrame"] as? String == "off")
        #expect(json["figureLineWidth"] as? Double == 1.5)
        #expect(json["figureMarkerSize"] as? Double == 3)
        #expect(json["figureTickSize"] as? Double == 7)
        #expect(json["figureTickRotation"] as? String == "30")
        #expect(json["figureColorbarLoc"] as? String == "bottom")
        #expect(json["figureColorbarWidth"] as? Double == 40)
        #expect(json["figureColorbarHeight"] as? Double == 5)
        #expect(json["decompositionInteractionsPath"] as? String == "/runs/interactions.csv")
        #expect(json["normaliseIntegration"] as? String == "fast")
        #expect(json["crossfitFolds"] as? Int == 3)
        #expect(json["normaliseAuto"] as? Bool == true)
        #expect(json["normaliseConvergenceMetric"] as? String == "global")
        #expect(json["normaliseTolerance"] as? String == "1%")
        #expect(json["normaliseStreak"] as? Int == 4)
        #expect(json["normaliseBatchSize"] as? Int == 20)
        #expect(json["normaliseMaxSamples"] as? Int == 200)
        #expect(json["decomposeInteractions"] as? Bool == true)
        #expect(json["resampleOverrides"] as? [String: Bool] == ["ws": false])
        #expect(json["scmBackend"] as? String == "deweathered")
        #expect(json["figureDPI"] as? Int == 600)
        #expect(json["normaliseControlVariates"] as? Bool == true)
        #expect(json["chronosBankPath"] as? String == "/runs/bank.pkl")
        #expect(json["chronosPairing"] as? String == "rank")
        #expect(json["chronosPointEstimate"] as? String == "quantile_mean")
        #expect(json["chronosDebiasResidual"] as? Bool == true)
        #expect(json["dateColumn"] as? String == "timestamp")
        #expect(json["configPath"] as? String == "/runs/run.yaml")
        #expect(json["imputeFilled"] as? Int == 119)
        #expect(json["clusterTSVPath"] as? String == "/runs/clusters/cluster_tsv.csv")
        #expect(json["figureReport"] as? String == "[figure] 4.9 pt")
        #expect(json["invertSpatialAlpha"] as? Double == 0.3)
        #expect(json["clusterTolerance"] as? String == "30min")
        #expect(json["separabilityNonlinear"] as? Bool == false)
        #expect(json["metFeatureTempUnit"] as? String == "K")
        #expect(json["rollingCores"] as? Int == 6)
        #expect(json["pdpKind"] as? String == "ale")
        #expect(json["pdpBins"] as? Int == 30)
        #expect(json["chronosPDPVars"] as? String == "t2m,ws")
        #expect(json["chronosPDPAnchors"] as? Int == 4)
        #expect(json["chronosPDPGrid"] as? Int == 15)
        #expect(json["chronosPDPHorizon"] as? Int == 36)
        #expect(json["chronosPDPRange"] as? String == "0.05,0.95")
        #expect(json["chronosPDPPastOnly"] as? String == "ws")
        #expect(json["attentionAnchor"] as? String == "2023-01-01")
        #expect(json["attentionHorizon"] as? Int == 24)
        #expect(json["attentionLayers"] as? String == "0,1")
        #expect(json["embedContextLength"] as? Int == 512)
        #expect(json["embedGroupCol"] as? String == "kind")
        #expect(json["embedKMin"] as? Int == 2)
        #expect(json["embedKMax"] as? Int == 6)
        #expect(json["embedMetric"] as? String == "cosine")
        #expect(json["embedProjection"] as? String == "umap")
        #expect(json["embedSeed"] as? Int == 3)
        #expect(json["benchFrequency"] as? String == "30min")
        #expect(json["benchWMKind"] as? String == "sweep")
        #expect(json["benchWMLambdas"] as? String == "0, 0.5")
        #expect(json["benchWMMethods"] as? String == "raw_linear")
        #expect(json["benchWMDays"] as? Int == 60)
        #expect(json["benchWMSamples"] as? Int == 120)
        #expect(json["benchWMNoise"] as? Double == 0.8)
        #expect(json["benchWMSeed"] as? Int == 9)
        #expect(json["networkDateCol"] as? String == "day")
        #expect(json["networkUnitCol"] as? String == "site")
        #expect(json["networkValueCol"] as? String == "pm")
        #expect(json["polarStatistic"] as? String == "p95")
        #expect(json["trendSeed"] as? Int == 123)
        #expect(json["saveEstimatorOutput"] as? String == "/adapters/saved")
        #expect(json["uncertaintyResample"] as? String == "ws, temp")
        #expect(json["uncertaintySeed"] as? Int == 99)
        #expect(json["uncertaintyCores"] as? Int == 4)
        #expect(json["uncertaintyModelConfig"] as? String == #"{"n_trials": 6}"#)
        #expect(json["scmPlaceboPlace"] as? String == "time")
        #expect(json["scmPlaceboEvery"] as? Int == 14)
        #expect(json["scmPlaceboPath"] as? String == "/runs/scm_placebo_space.csv")
        #expect(json["scmAllSummaryPath"] as? String == "/runs/scm_all_att.csv")
        #expect(json["scmAllPseudoP"] as? Double == 0.25)
        #expect(json["scmAllRank"] as? Int == 1)
        #expect(json["scmAllUnits"] as? Int == 4)
        #expect(json["scmLatCol"] as? String == "lat")
        #expect(json["scmConformalPerm"] as? Int == 500)
        #expect(json["scmPretrendAlpha"] as? Double == 0.01)
        #expect(json["scmUncertaintyMethod"] as? String == "bootstrap")
        #expect(json["scmSimilarityKeep"] as? Int == 5)
        #expect(json["scmSimilarityMethod"] as? String == "jepa")
        #expect(json["scmDonutRadii"] as? String == "0,30")
        #expect(json["scmDonutMinDonors"] as? Int == 4)
        #expect(json["scmScreenMinKm"] as? String == "5")
        #expect(json["scmScreenMaxKm"] as? String == "120")
        #expect(json["scmScreenSectors"] as? String == "N,NE")
        #expect(json["scmScreenNSectors"] as? Int == 6)
        #expect(json["scmPrepareMinCoverage"] as? Double == 0.8)
        #expect(json["scmPrepareFreq"] as? String == "W")
        #expect(json["scmMLBackend"] as? String == "lightgbm")
        #expect(json["scmMLBudget"] as? Int == 50)
        #expect(json["scmBayesDraws"] as? Int == 400)
        #expect(json["scmPlaceboMinPre"] as? Int == 45)
        #expect(json["scmConformalRefit"] as? Bool == true)
        #expect(json["scmConformalATT"] as? Double == -3.1)
        #expect(json["scmEventStudyPath"] as? String == "/runs/scm_event_study.csv")
        #expect(json["scmEventStudyPre"] as? Int == 212)
        #expect(json["scmEventStudyPost"] as? Int == 154)
        #expect(
            json["scmPretrendVerdict"] as? String
                == "ok: no significant pre-trend (p=0.886, drift=0.91)")
        #expect(json["scmPretrendP"] as? Double == 0.886)
        #expect(json["scmPretrendDrift"] as? Double == 0.91)
        #expect(json["scmPretrendN"] as? Int == 212)
        #expect(json["scmLooPath"] as? String == "/runs/scm_loo.csv")
        #expect(json["scmSimilarityUnits"] as? [String] == ["D", "B", "C"])
        #expect(json["scmSpatialPlaced"] as? Int == 3)
        let donut = json["scmDonutPoints"] as? [[String: Any]]
        #expect(donut?.count == 2)
        #expect(donut?.last?["spec"] as? String == "donut>=25km")
        #expect(donut?.last?["att"] as? Double == -2.6)
        #expect(donut?.last?["nDropped"] as? Int == 1)
        #expect(json["scmScreenKept"] as? [String] == ["B", "C"])
        #expect(json["scmScreenDropped"] as? [String] == ["D"])
        #expect(json["scmPreparedUnits"] as? Int == 4)
        #expect(json["scmPreparedRowsPerUnit"] as? Int == 456)
        #expect(json["scmPreparedDonorRatio"] as? Double == 0.02)
        #expect(json["scmHonestMethod"] as? String == "smoothness")
        #expect(json["scmHonestCI"] as? Double == 0.9)
        #expect(json["scmHonestHorizon"] as? Int == 30)
        #expect(json["scmHonestGrid"] as? String == "0,0.5")
        #expect(json["scmHonestPath"] as? String == "/runs/scm_honest_did.csv")
        let honest = json["scmHonestPoints"] as? [[String: Any]]
        #expect(honest?.count == 2)
        #expect(honest?.last?["m"] as? Double == 1.0)
        #expect(honest?.last?["ciHigh"] as? Double == -1.7)
        #expect(honest?.last?["containsZeroCI"] as? Bool == true)
        #expect(json["scmHonestATT"] as? Double == -3.1)
        #expect(json["scmHonestBreakdownM"] as? Double == 0.9)
        #expect(json["scmHonestBreakdownMID"] as? Double == 1.2)
        #expect(json["scmHonestPre"] as? Int == 212)
        #expect(json["scmHonestPost"] as? Int == 154)
        #expect(json["scmHonestMethodDone"] as? String == "relative_magnitude")
        #expect(json["scmHonestCIDone"] as? Double == 0.95)
        #expect(json["scmStaggeredTreated"] as? String == "T1,T2")
        #expect(json["scmStaggeredCutoffs"] as? String == "T1=2023-03-02,T2=2023-04-01")
        #expect(json["scmStaggeredIncludeNYT"] as? Bool == true)
        #expect(json["scmStaggeredHorizon"] as? Int == 20)
        #expect(json["scmStaggeredBackend"] as? String == "sdid")
        #expect(json["scmStaggeredPath"] as? String == "/runs/scm_staggered.csv")
        #expect(json["scmStaggeredUnits"] as? Int == 2)
        #expect(json["scmStaggeredEffect"] as? Double == -2.0)
        #expect(json["scmStaggeredP"] as? Double == 0.02)
        let staggered = json["scmStaggeredPoints"] as? [[String: Any]]
        #expect(staggered?.count == 2)
        #expect(staggered?.first?["eventTime"] as? Int == 0)
        #expect(staggered?.first?["ciLow"] as? Double == -2.4)
        #expect(staggered?.last?["ciLow"] == nil && staggered?.last?["pValue"] == nil)
        #expect(json["worldRolloutStart"] as? String == "2023-01-31")
        #expect(json["worldRolloutEnd"] as? String == "2023-02-05")
        #expect(json["worldRolloutScenario"] as? String == "/runs/scenario.csv")
        #expect(json["worldRolloutScale"] as? Double == 0.0)
        #expect(json["worldRolloutShifts"] as? String == "ws=*1.2, temp=+2")
        #expect(json["worldRolloutSpeciesScale"] as? String == "NO2=0.8")
        #expect(json["worldRolloutBoots"] as? Int == 40)
        #expect(json["worldRolloutBlockHours"] as? Int == 12)
        #expect(json["worldRolloutCarryover"] as? Bool == false)
        #expect(json["worldModelPath"] as? String == "/runs/world_model.json.gz")
        #expect(json["worldRolloutPath"] as? String == "/runs/world_rollout.csv")
        #expect(json["worldRolloutSummaryPath"] as? String == "/runs/world_rollout_summary.json")
        #expect(json["worldRolloutSpecies"] as? [String] == ["NO2"])
        #expect(json["worldRolloutSteps"] as? Int == 121)
        #expect(json["worldRolloutMeanDiff"] as? Double == 1.5)
        #expect(json["worldRolloutPct"] as? Double == -13.6)
        #expect(json["worldRolloutCertReliable"] as? Bool == true)
        #expect(json["trajPrefix"] as? String == "tr_")
        #expect(json["receptorMethod"] as? String == "wpscf")
        #expect(json["trajectoryFeaturesRows"] as? Int == 120)
        #expect(json["receptorGridCells"] as? Int == 240)
        #expect(json["footprintBLHCoupled"] as? Bool == false)
        #expect(json["footprintDecayHours"] as? String == "18")
        #expect(json["footprintScavenging"] as? String == "0.2")
        #expect(json["trajRegionFiles"] as? String == "belt=/data/belt.geojson")
        #expect(json["physicsBLHFactor"] as? String == "0.5")
        #expect(json["physicsMinBLH"] as? String == "50")
        #expect(json["physicsFallbackOn"] as? Bool == false)
        #expect(json["physicsFallbackHeight"] as? Double == 800.0)
        #expect(json["physicsHorizons"] as? Bool == true)
        #expect(json["hysplitSiteList"] as? String == "A, 1, 2")
        #expect(json["hysplitHeights"] as? String == "100, 500")
        #expect(json["hysplitDiagPressure"] as? Bool == false)
        #expect(json["hysplitDiagRainfall"] as? Bool == true)
        #expect(json["footprintPath"] as? String == "/runs/footprint_matrix.csv")
        #expect(json["footprintTimes"] as? Int == 72)
        #expect(json["footprintRegions"] as? [String] == ["urban", "rural"])
        #expect(json["inversionMatrix"] as? String == "/runs/footprint_matrix.csv")
        #expect(json["inversionSeries"] as? String == "/runs/site.csv")
        #expect(json["inversionAlpha"] as? String == "1,10")
        #expect(json["inversionNonNegative"] as? Bool == false)
        #expect(json["inversionBootstraps"] as? Int == 40)
        #expect(json["inversionWindowDays"] as? String == "7")
        #expect(
            json["sourceInversionPath"] as? String
                == "/runs/inv/source_inversion_regions.csv")
        #expect(
            json["sourceInversionContributionsPath"] as? String
                == "/runs/inv/source_inversion_contributions.csv")
        #expect(json["sourceInversionR2"] as? Double == 0.94)
        #expect(json["sourceInversionTop"] as? String == "urban")
        #expect(json["sourceInversionRegionsCount"] as? Int == 2)
        #expect(
            json["benchWMPath"] as? String
                == "/runs/world_benchmark/world_benchmark.csv")
        #expect(json["benchWMRows"] as? Int == 6)
        #expect(
            json["benchWMFamiliesDone"] as? [String]
                == ["F1_additive", "F2_multiplicative"])
        #expect(json["benchWMSweep"] as? Bool == true)
        let best = try #require((json["benchWMBest"] as? [[String: Any]])?.first)
        #expect(best["method"] as? String == "separable_wm")
        #expect(best["nrmsePct"] as? Double == 12.5)
        #expect(best["eventRecoveryPct"] as? Double == 91.0)
        #expect(json["chronosPDPPath"] as? String == "/runs/pdp/chronos_pdp.csv")
        #expect(json["chronosPDPRows"] as? Int == 6)
        #expect(
            json["chronosPDPVariablesDone"] as? [String] == ["t2m"])
        let curves = try #require(json["chronosPDPCurves"] as? [[String: Any]])
        #expect(curves.first?["variable"] as? String == "t2m")
        #expect(
            json["attentionPath"] as? String == "/runs/attention/attention_groups.csv")
        #expect(json["attentionTargetShare"] as? Double == 0.7)
        #expect(json["attentionCovariateShare"] as? Double == 0.3)
        #expect(json["attentionAnchorUsed"] as? String == "2023-01-01")
        #expect(
            json["embedVectorsPath"] as? String
                == "/runs/embedding/embedding_vectors.csv")
        #expect(json["embedSites"] as? Int == 8)
        #expect(json["embedDims"] as? Int == 768)
        #expect(json["embedContextUsed"] as? Int == 512)
        let points = try #require(json["embedPoints"] as? [[String: Any]])
        #expect(points.first?["site"] as? String == "A")
        #expect(points.first?["group"] as? String == "urban")
        #expect(json["embedGroups"] as? [String] == ["urban", "rural"])
        let silhouette = try #require(json["embedSilhouette"] as? [String: Any])
        #expect(silhouette["rows"] as? Int == 2)
        let groups = try #require(json["attentionGroups"] as? [[String: Any]])
        #expect(groups.first?["variable"] as? String == "PM2.5")
        #expect(groups.first?["share"] as? Double == 0.7)
        let times = try #require(json["attentionTimeSeries"] as? [String: Any])
        #expect(times["rows"] as? Int == 2)
        #expect(json["hysplitMetDir"] as? String == "/data/gdas")
        #expect(json["hysplitStepH"] as? Int == 12)
        #expect(json["hysplitFeaturesRows"] as? Int == 14)
        #expect(json["gdasMissing"] as? [String] == ["gdas1.jan20.w3"])
        #expect(json["stationProvider"] as? String == "eea")
        #expect(json["stationSource"] as? String == "aqe")
        #expect(json["stationCountry"] as? String == "DE")
        #expect(json["stationKey"] as? String == "secret")
        #expect(json["stationPollutants"] as? String == "PM10, NO2")
        #expect(json["stationCodes"] as? String == "DE0001")
        #expect(json["stationFrom"] as? String == "2020-01-01")
        #expect(json["stationTo"] as? String == "2020-12-31")
        #expect(json["stationMet"] as? String == "cds")
        #expect(json["stationListPath"] as? String == "/runs/stations/stations-abcd1234.csv")
        #expect(json["stationListRows"] as? Int == 42)
        #expect(json["stationDataPath"] as? String == "/runs/stations/station_data-abcd1234.csv")
        #expect(json["stationDataRows"] as? Int == 8760)
        #expect(json["stationDataStations"] as? Int == 2)
        #expect(json["stationDataPollutants"] as? [String] == ["PM2.5", "NO2"])
        #expect(json["eventScorePath"] as? String == "/runs/anomaly_scores-abcd1234.csv")
    }

    @Test func an_older_session_missing_keys_falls_back_to_the_defaults() throws {
        let json = #"{"tablePath": "/tmp/table.csv", "target": "NO2"}"#
        let state = try JSONDecoder().decode(SessionState.self, from: Data(json.utf8))
        #expect(state.version == 1)
        #expect(state.tablePath == "/tmp/table.csv")
        #expect(state.target == "NO2")
        #expect(state.backend == "lightgbm")
        #expect(state.samples == 100)
        #expect(state.timeVariables == [])
        #expect(state.lightgbm.trials == 50)
        #expect(state.scmBackend == "ascm")
        #expect(state.normaliseBlockMode == "independent")
        #expect(state.benchShuffle && state.uncertaintyBackend == "lightgbm")
        #expect(
            state.reportFormat == "html" && !state.reportEmbedFigure
                && state.pdpGridPoints == 50)
        #expect(state.pdpKind == "pdp" && state.pdpBins == 20)
        #expect(state.chronosPDPAnchors == 8 && state.chronosPDPGrid == 25)
        #expect(state.chronosPDPRange == "0.01,0.99" && state.chronosPDPHorizon == 0)
        #expect(state.attentionLayers == "all" && state.attentionAnchor == "")
        #expect(state.chronosPDPPath == nil && state.chronosPDPCurves == [])
        #expect(state.attentionPath == nil && state.attentionGroups == [])
        #expect(state.attentionTimeSeries == nil && state.attentionTargetShare == nil)
        #expect(state.attentionNLayers == 0 && state.attentionAnchorUsed == "")
        #expect(state.embedContextLength == 0 && state.embedGroupCol == "")
        #expect(state.embedKMin == 2 && state.embedKMax == 11)
        #expect(state.embedMetric == "euclidean" && state.embedProjection == "pca")
        #expect(state.embedSeed == 0 && state.embedVectorsPath == nil)
        #expect(
            state.embedPoints.isEmpty && state.embedGroups.isEmpty
                && state.embedSilhouette == nil)
        #expect(state.crossfitFolds == 5)
        #expect(!state.normaliseAuto && state.normaliseConvergenceMetric == "series")
        #expect(
            state.normaliseTolerance == "" && state.normaliseStreak == 0
                && state.normaliseBatchSize == 100 && state.normaliseMaxSamples == 5000)
        #expect(state.imputeFilled == 0 && state.figurePath == nil)
        #expect(state.saveEstimatorOutput == nil)
        #expect(state.clusterSummaryPath == nil && state.backtestSummary == "")
        #expect(state.backtestPredictionsPath == nil)
        #expect(state.invertSpatialAlpha == 0 && state.invertSeed == 0)
        #expect(state.clusterDateCol == "" && state.clusterMaxClusters == 0)
        #expect(state.separabilityNonlinear && state.separabilitySeed == 0)
        #expect(state.metFeatureTau == 12 && state.metFeatureTempUnit == "auto")
        #expect(state.rollingCores == 0 && state.benchStartDate == "")
        #expect(state.benchFrequency == "h")
        #expect(state.benchWMKind == "families" && state.benchWMDays == 45)
        #expect(state.benchWMSamples == 80 && state.benchWMNoise == 1.2)
        #expect(state.benchWMSeed == 0 && state.benchWMPath == nil)
        #expect(state.benchWMRows == 0 && state.benchWMBest == [])
        #expect(state.benchWMFamiliesDone == [] && state.benchWMMethodsDone == [])
        #expect(state.scmPlaceboPlace == "space" && state.scmPlaceboEvery == 7)
        #expect(state.scmAllSummaryPath == nil && state.scmAllUnits == 0)
        #expect(state.scmLatCol == "" && state.scmConformalPerm == 1000)
        #expect(state.scmUncertaintyMethod == "jackknife" && state.scmUncertaintyB == 200)
        #expect(state.scmSimilarityKeep == 10 && state.scmSimilarityUnits == [])
        #expect(
            state.scmSimilarityMethod == "embedding" && state.scmDonutRadii == "0,25,50,100")
        #expect(state.scmDonutMinDonors == 3 && state.scmDonutPath == nil)
        #expect(
            state.worldRolloutScale == 1.0 && state.worldRolloutCarryover
                && state.worldRolloutBlockHours == 24 && state.worldRolloutBoots == 0)
        #expect(
            state.worldRolloutPath == nil && state.worldRolloutSpecies == []
                && state.worldModelPath == nil && !state.worldRolloutCertReliable)
        #expect(state.scmDonutPoints.isEmpty)
        #expect(
            state.scmScreenMinKm == "" && state.scmScreenMaxKm == ""
                && state.scmScreenSectors == "" && state.scmScreenNSectors == 8)
        #expect(state.scmPrepareMinCoverage == 0.65 && state.scmPrepareFreq == "D")
        #expect(
            state.scmScreenPath == nil && state.scmScreenKept == []
                && state.scmScreenDropped == [])
        #expect(state.scmPreparedPath == nil && state.scmPreparedDonorRatio == nil)
        #expect(
            state.scmHonestMethod == "relative_magnitude" && state.scmHonestCI == 0.95
                && state.scmHonestHorizon == 0 && state.scmHonestGrid == "")
        #expect(state.scmHonestPath == nil && state.scmHonestPoints.isEmpty)
        #expect(state.scmHonestATT == nil && state.scmHonestBreakdownM == nil)
        #expect(state.scmHonestPre == 0 && state.scmHonestPost == 0)
        #expect(state.scmHonestMethodDone == "" && state.scmHonestCIDone == nil)
        #expect(
            state.scmStaggeredTreated == "" && state.scmStaggeredCutoffs == ""
                && !state.scmStaggeredIncludeNYT && state.scmStaggeredHorizon == 0
                && state.scmStaggeredBackend == "ascm")
        #expect(state.scmStaggeredPath == nil && state.scmStaggeredUnits == 0)
        #expect(state.scmStaggeredPoints.isEmpty)
        #expect(state.scmStaggeredEffect == nil && state.scmStaggeredEventsPath == nil)
        #expect(state.scmMLBackend == "flaml" && state.scmMLBudget == 0)
        #expect(state.scmBayesDraws == 1000)
        #expect(state.scmPlaceboMinPre == 30 && !state.scmConformalRefit)
        #expect(state.trendSeed == 0 && state.polarStatistic == "mean")
        #expect(state.networkDateCol == "" && state.networkValueCol == "")
        #expect(
            state.uncertaintyResample == "" && state.uncertaintySeed == 0
                && state.uncertaintyCores == 0 && state.uncertaintyModelConfig == "")
        #expect(state.scmLooPath == nil && state.scmSpatialPlaced == 0)
        #expect(state.scmEventStudyPath == nil && state.scmEventStudyPre == 0)
        #expect(state.scmPretrendAlpha == 0.05 && state.scmPretrendP == nil)
        #expect(state.scmPretrendVerdict == "" && state.scmPretrendN == 0)
        #expect(state.trajPrefix == "traj_" && state.trajPhysics)
        #expect(state.trajMinHours == 0 && state.trajRegionFile == nil)
        #expect(state.receptorMethod == "wcwt" && state.receptorValueCol == "value")
        #expect(state.trajectoryFeaturesPath == nil && state.receptorGridMatched == 0)
        #expect(
            state.footprintBLHCoupled && state.footprintDecayHours == ""
                && state.footprintScavenging == "")
        #expect(
            state.trajRegionFiles == "" && state.physicsBLHFactor == ""
                && state.physicsMinBLH == "")
        #expect(
            state.physicsFallbackOn && state.physicsFallbackHeight == 1500.0
                && !state.physicsHorizons)
        #expect(
            state.hysplitSiteList == "" && state.hysplitHeights == ""
                && state.hysplitDiagPressure && state.hysplitDiagRainfall
                && state.hysplitDiagBLH && state.hysplitDiagRH && state.hysplitDiagTemp)
        #expect(state.footprintPath == nil && state.footprintTimes == 0)
        #expect(state.footprintRegions == [])
        #expect(state.inversionMatrix == nil && state.inversionSeries == nil)
        #expect(state.inversionValueCol == "" && state.inversionAlpha == "")
        #expect(state.inversionNonNegative && state.inversionBootstraps == 0)
        #expect(state.inversionSeed == 0 && state.inversionWindowDays == "")
        #expect(state.inversionStepDays == "")
        #expect(
            state.sourceInversionPath == nil
                && state.sourceInversionContributionsPath == nil)
        #expect(state.sourceInversionR2 == nil && state.sourceInversionRegionsCount == 0)
        #expect(state.sourceInversionTop == "" && state.sourceInversionNObs == 0)
        #expect(state.hysplitExec == nil && state.hysplitStepH == 6)
        #expect(state.hysplitFeaturesPath == nil && state.gdasMissing == [])
        #expect(state.stationProvider == "uk" && state.stationSource == "aurn")
        #expect(state.stationPollutants == "PM2.5, NO2, O3" && state.stationMet == "openmeteo")
        #expect(state.stationKey == "" && state.stationCodes == "")
        #expect(state.stationListPath == nil && state.stationDataRows == 0)
        #expect(state.stationDataPollutants == [])
        #expect(state.eventScorePath == nil)
    }

    @Test func the_window_hands_its_state_over_sorted_and_whole() {
        let model = AppModel()
        model.panel = .normalise
        model.tablePath = "/tmp/table.csv"
        model.target = "NO2"
        model.covariates = ["ws", "t2m", "NO2"]
        model.timeVariables = ["hour", "date_unix"]
        model.normaliseIntegration = "exact"
        model.decomposeGroups = "Wind=ws"
        model.resampleOverrides = ["ws": false]
        model.latestRun = "/runs/train.joblib"
        model.decompositionPath = "/runs/decomposition.csv"
        model.eventScorePath = "/runs/anomaly_scores-abcd1234.csv"
        model.lagMaxAR = 12
        model.pdpGridPoints = 60
        model.pdpKind = "ale"
        model.pdpBins = 25
        model.uncertaintyModels = 8
        model.scmBackend = "deweathered"
        model.figureDPI = 600
        model.eventsAdaptive = true
        model.normaliseControlVariates = true
        model.crossfitFolds = 4
        model.normaliseAuto = true
        model.normaliseConvergenceMetric = "global"
        model.normaliseTolerance = "2%"
        model.normaliseStreak = 5
        model.normaliseBatchSize = 40
        model.normaliseMaxSamples = 400
        model.invertBootstraps = 100
        model.clusterSite = "BJ"
        model.separabilitySeed = 3
        model.metFeatureGroup = "site"

        let state = model.sessionState()
        #expect(state.panel == "normalise")
        #expect(state.tablePath == "/tmp/table.csv")
        #expect(state.covariates == ["NO2", "t2m", "ws"])
        #expect(state.timeVariables == ["date_unix", "hour"])
        #expect(state.normaliseIntegration == "exact")
        #expect(state.decomposeGroups == "Wind=ws")
        #expect(state.resampleOverrides == ["ws": false])
        #expect(state.latestRun == "/runs/train.joblib")
        #expect(state.decompositionPath == "/runs/decomposition.csv")
        #expect(state.eventScorePath == "/runs/anomaly_scores-abcd1234.csv")
        #expect(state.lagMaxAR == 12 && state.pdpGridPoints == 60)
        #expect(state.pdpKind == "ale" && state.pdpBins == 25)
        #expect(state.uncertaintyModels == 8 && state.scmBackend == "deweathered")
        #expect(state.figureDPI == 600 && state.eventsAdaptive)
        #expect(state.normaliseControlVariates)
        #expect(state.crossfitFolds == 4)
        #expect(state.normaliseAuto && state.normaliseConvergenceMetric == "global")
        #expect(
            state.normaliseTolerance == "2%" && state.normaliseStreak == 5
                && state.normaliseBatchSize == 40 && state.normaliseMaxSamples == 400)
        #expect(state.invertBootstraps == 100 && state.clusterSite == "BJ")
        #expect(state.separabilitySeed == 3 && state.metFeatureGroup == "site")
    }

    @Test func a_written_session_is_the_file_that_reopens() throws {
        let model = AppModel()
        model.tablePath = "/tmp/table.csv"
        model.target = "NO2"
        model.panel = .events
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("session-\(UUID().uuidString).json").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        try model.saveSession(to: path)

        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let state = try JSONDecoder().decode(SessionState.self, from: data)
        #expect(state.tablePath == "/tmp/table.csv")
        #expect(state.target == "NO2")
        #expect(state.panel == "events")
    }
}

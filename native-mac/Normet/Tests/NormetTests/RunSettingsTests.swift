import Foundation
import Testing

@testable import Normet

/// What the next fit is given, and what Normalise resamples.
@MainActor
@Suite("run settings")
struct RunSettingsTests {
    private func model() -> AppModel {
        let model = AppModel()
        model.tablePath = "/tmp/table.csv"
        model.target = "NO2"
        model.covariates = ["ws", "temp", "NO2"]
        return model
    }

    @Test @MainActor func the_world_model_is_listed_in_the_workflow_after_events() {
        #expect(
            PanelGroup.workflow.panels == [
                .data, .model, .normalise, .decompose, .trend, .events, .worldModel, .rolling,
                .pdp, .uncertainty,
            ])
        #expect(PanelGroup.models.panels == [.scm, .network, .transport])
    }

    @Test func every_time_variable_is_ticked_until_one_is_left_out() {
        let model = model()
        #expect(
            model.predictorList
                == ["temp", "ws", "date_unix", "day_julian", "weekday", "hour"])

        model.timeVariables = ["hour", "date_unix"]
        #expect(model.timeList == ["date_unix", "hour"])
        #expect(model.predictorList == ["temp", "ws", "date_unix", "hour"])
        // The calendar is never resampled, whatever is ticked.
        #expect(model.covariateList == ["temp", "ws"])
    }

    @Test func only_an_emission_decomposition_needs_a_time_variable() {
        let model = model()
        model.timeVariables = []
        model.decomposeMethod = "emission"
        #expect(model.canFit)
        #expect(!model.canDecompose)

        model.decomposeMethod = "meteorology"
        #expect(model.canDecompose)
    }

    @Test func the_meteorology_split_names_its_players_and_interactions() throws {
        let model = model()
        model.decomposeMethod = "meteorology"
        #expect(model.decomposeNamesPlayers)
        #expect(model.decomposeEffectiveAttribution == "sequential")
        var command = try #require(model.decomposeRequest())
        #expect(!command.contains("--groups"))
        #expect(!command.contains("--attribution"))
        #expect(!command.contains("--interactions"))

        // The library resolves "auto" to Shapley once the field groups players.
        model.decomposeGroups = "Wind=ws; Thermo=temp"
        #expect(model.decomposePlayerCount == 2)
        #expect(model.decomposeEffectiveAttribution == "shapley")
        #expect(model.decomposeGroupsProblem == nil)
        command = try #require(model.decomposeRequest())
        let groups = try #require(command.firstIndex(of: "--groups"))
        #expect(command[groups + 1] == "Wind=ws; Thermo=temp")
        #expect(!command.contains("--attribution"))

        model.decomposeAttribution = "shapley"
        command = try #require(model.decomposeRequest())
        let attribution = try #require(command.firstIndex(of: "--attribution"))
        #expect(command[attribution + 1] == "shapley")
        model.decomposeInteractions = true
        command = try #require(model.decomposeRequest())
        #expect(command.contains("--interactions"))
        let interactions = try #require(command.firstIndex(of: "--interactions-out"))
        #expect(command[interactions + 1] == "interactions.csv")

        // The emission split and the world model attribute to no players.
        model.decomposeMethod = "emission"
        command = try #require(model.decomposeRequest())
        #expect(!command.contains("--groups"))
        #expect(!command.contains("--interactions"))
        model.decomposeMethod = "meteorology"
        model.backend = FitSettings.worldModel
        command = try #require(model.decomposeRequest())
        #expect(!command.contains("--groups"))
        #expect(!command.contains("--interactions"))
    }

    @Test func a_group_field_the_engine_would_reject_stops_the_run() {
        let model = model()
        model.decomposeMethod = "meteorology"
        model.decomposeGroups = "Wind ws"
        #expect(model.decomposeGroupsProblem != nil)
        #expect(!model.canDecompose)
        model.decomposeGroups = "Wind=ws; Air=blh"
        #expect(model.decomposeGroupsProblem != nil)
        model.decomposeGroups = "Wind=ws,temp; Thermo=temp"
        #expect(model.decomposeGroupsProblem != nil)
        model.decomposeGroups = "met_total=ws"
        #expect(model.decomposeGroupsProblem != nil)
        model.decomposeGroups = "Wind=ws; Thermo=temp"
        #expect(model.decomposeGroupsProblem == nil)
        #expect(model.canDecompose)

        // Exact Shapley over more than 10 players needs groups or a sampled run.
        model.covariates = Set((0..<11).map { "v\($0)" })
        model.decomposeGroups = ""
        model.decomposeAttribution = "shapley"
        #expect(model.decomposePlayerCount == 11)
        #expect(model.decomposeGroupsProblem != nil)
        model.decomposeAttribution = "sequential"
        #expect(model.decomposeGroupsProblem == nil)
    }

    @Test func suggest_groups_puts_the_known_variables_in_physical_groups() {
        let model = model()
        model.covariates = ["ws", "t2m", "rh2m", "blh", "tcc", "traffic", "NO2"]
        model.decomposeMethod = "meteorology"
        model.suggestDecomposeGroups()
        #expect(
            model.decomposeGroups
                == "Boundary layer and pressure=blh; Temperature and humidity=rh2m,t2m; "
                + "Sky and rain=tcc; Wind=ws")
        // Four groups plus "traffic", which no preset recognises, alone.
        #expect(model.decomposePlayerCount == 5)
        #expect(model.decomposeGroupsProblem == nil)
        model.decomposeGroups = ""
        #expect(model.decomposePlayerCount == model.covariateList.count)
    }

    @Test func the_chosen_backend_s_parameters_and_the_split_go_to_the_engine() throws {
        let model = model()
        model.timeVariables = ["hour"]
        model.lightgbm.trials = 7
        model.lightgbm.leavesMax = 63
        model.split.method = "ts"
        model.split.trainFraction = 0.6
        #expect(
            Array(model.fitSettings.options.prefix(8))
                == [
                    "--backend", "lightgbm", "--split-method", "ts",
                    "--train-fraction", "0.6", "--seed", "7654321",
                ])
        var config = try sent(model)
        #expect(config["n_trials"]?.intValue == 7)
        #expect(config["num_leaves_max"]?.intValue == 63)
        // Left to the engine, so not sent at all.
        #expect(config["num_leaves_min"] == nil)
        #expect(config["max_iter"] == nil)

        model.backend = "flaml"
        model.flaml.estimators = ["rf", "lgbm"]
        config = try sent(model)
        #expect(config["n_trials"] == nil)
        #expect(config["max_iter"]?.intValue == 30)
        #expect(
            config["estimator_list"]?.arrayValue?.compactMap(\.stringValue) == ["lgbm", "rf"])
    }

    @Test func settings_the_engine_cannot_use_stop_the_fit_until_restored() {
        let model = model()
        #expect(model.canFit && model.trainingIsDefault)

        model.lightgbm.learningRateMax = 0.001
        #expect(model.trainingProblem != nil)
        #expect(!model.canFit && !model.canDecompose)
        // The other backend's settings are not the ones in use.
        model.backend = "flaml"
        #expect(model.canFit)
        model.flaml.estimators = []
        #expect(!model.canFit)

        model.restoreTrainingDefaults()
        #expect(model.canFit && model.flaml == FlamlSettings())
        model.backend = "lightgbm"
        #expect(!model.canFit)
        model.restoreTrainingDefaults()
        #expect(model.canFit)
    }

    @Test func normalise_applies_the_trained_model_to_every_predictor_but_the_calendar() throws {
        let model = model()
        #expect(!model.canNormalise)
        #expect(model.normaliseRequest() == nil)

        let fit = model.fitSettings
        model.trained = TrainedModel(runPath: "/tmp/model.joblib", settings: fit)
        #expect(model.resampleList == ["temp", "ws"])
        #expect(!model.modelIsStale)
        var request = try #require(model.normaliseRequest())
        #expect(
            request.command == [
                "normalise", "/tmp/model.joblib", "--seed", "7654321",
                "--resample-vars", "temp,ws",
                "--out", "normalised.csv", "--run-path", "run",
            ])

        model.resampleOverrides["hour"] = true
        model.resampleOverrides["temp"] = false
        #expect(model.resampleList == ["ws", "hour"])
        model.resampleAll(false)
        #expect(!model.canNormalise)
        model.resampleAll(true)
        #expect(model.resampleList == fit.predictors)
        model.resampleAll(nil)
        #expect(model.resampleList == ["temp", "ws"])

        // A change on Model leaves the saved model, and what it predicts from, alone.
        model.covariates = ["ws"]
        #expect(model.modelIsStale)
        request = try #require(model.normaliseRequest())
        #expect(request.record.fit == fit)
        #expect(request.record.variables == ["temp", "ws"])
    }

    @Test func adaptive_sampling_sends_the_convergence_dials_only_when_on() throws {
        let model = model()
        let fit = model.fitSettings
        model.trained = TrainedModel(runPath: "/tmp/model.joblib", settings: fit)
        #expect(model.normaliseAutoOptions == [])

        model.normaliseAuto = true
        var options = model.normaliseAutoOptions
        #expect(options.first == "--auto")
        #expect(options.suffix(2) == ["--history-out", "convergence_history.csv"])
        // Blank/zero/series/defaults leave the engine's own choices implicit.
        #expect(!options.contains("--convergence-tol"))
        #expect(!options.contains("--stability-streak"))
        #expect(!options.contains("--convergence-metric"))

        model.normaliseConvergenceMetric = "global"
        model.normaliseTolerance = " 1% "
        model.normaliseStreak = 4
        model.normaliseBatchSize = 20
        model.normaliseMaxSamples = 200
        let command = try #require(model.normaliseRequest()).command
        let metric = try #require(command.firstIndex(of: "--convergence-metric"))
        #expect(command[metric + 1] == "global")
        let tolerance = try #require(command.firstIndex(of: "--convergence-tol"))
        #expect(command[tolerance + 1] == "1%")
        let streak = try #require(command.firstIndex(of: "--stability-streak"))
        #expect(command[streak + 1] == "4")
        #expect(command.contains("--auto") && command.contains("--batch-size"))
        #expect(command.contains("--max-samples"))

        // The adaptive batches replace Monte Carlo's fixed draw count.
        model.normaliseEngine = "mc"
        let mc = try #require(model.normaliseRequest()).command
        #expect(mc.contains("--auto") && !mc.contains("--n-samples"))
    }

    @Test func cross_fit_predicts_each_block_out_of_fold() throws {
        let model = model()
        model.normaliseEngine = "crossfit"
        #expect(model.normaliseFitsItsOwnModel)
        #expect(model.normalisePredictors == ["temp", "ws", "weekday", "hour"])
        var request = try #require(model.normaliseRequest())
        #expect(request.command.prefix(2) == ["do-all", "/tmp/table.csv"])
        #expect(request.command.contains("--cross-fit"))
        #expect(!request.command.contains("--normalise-method"))
        // Five folds is the engine's own default and stays implicit.
        #expect(!request.command.contains("--cv-folds"))
        #expect(request.record.modelRun == nil)

        model.crossfitFolds = 3
        request = try #require(model.normaliseRequest())
        let folds = try #require(request.command.firstIndex(of: "--cv-folds"))
        #expect(request.command[folds + 1] == "3")
        let ran = model.methodsInfo()["ran"]
        #expect(ran?["build_model"]?["out_of_fold"] == .bool(true))
        #expect(ran?["crossfit_normalise"]?["n_splits"] == .int(3))
    }

    @Test func dml_fits_its_own_models_from_the_model_page_settings() throws {
        let model = model()
        model.normaliseEngine = "dml"
        // The slow calendar belongs to its baseline.
        #expect(model.normalisePredictors == ["temp", "ws", "weekday", "hour"])
        let request = try #require(model.normaliseRequest())
        #expect(request.command.prefix(2) == ["do-all", "/tmp/table.csv"])
        #expect(request.command.contains("--model-config"))
        let engine = try #require(request.command.firstIndex(of: "--normalise-method"))
        #expect(request.command[engine + 1] == "dml")
        #expect(request.record.modelRun == nil)

        let build = model.methodsInfo()["ran"]?["build_model"]
        #expect(build?["out_of_fold"] == .bool(true))
        #expect(
            build?["covariates"]?.arrayValue?.compactMap(\.stringValue)
                == ["temp", "ws", "weekday", "hour"])
    }

    @Test func a_dataset_must_supply_every_resampled_variable() throws {
        let model = model()
        model.trained = TrainedModel(runPath: "/tmp/model.joblib", settings: model.fitSettings)
        model.poolSource = "custom"
        #expect(!model.canNormalise)

        model.poolPath = "/tmp/pool.csv"
        model.poolTable = try table(columns: ["ws"])
        #expect(model.poolMissing == ["temp"])
        #expect(!model.canNormalise)

        model.poolTable = try table(columns: ["ws", "temp"])
        model.resampleOverrides["hour"] = true
        // Without dates the calendar cannot be derived.
        #expect(model.poolMissing == ["hour"])
        model.poolTable = try table(columns: ["date", "ws", "temp"])
        #expect(model.poolMissing.isEmpty)
        let request = try #require(model.normaliseRequest())
        #expect(request.command.suffix(2) == ["--resample-data", "/tmp/pool.csv"])
        let step = model.methodsInfo()["ran"]?["normalise"]
        #expect(step?["resample_rows"]?.intValue == 48)

        model.poolTable = try table(columns: ["ws", "temp"])
        model.resampleOverrides = [:]
        #expect(!model.poolNeedsDate && model.canNormalise)
        model.normaliseEngine = "dml"
        #expect(model.poolNeedsDate && !model.canNormalise)

        // Back on the record, the dataset stays chosen but is not used.
        model.poolSource = "record"
        #expect(model.canNormalise)
        #expect(model.normaliseRequest()?.command.contains("--resample-data") == false)
    }

    @Test func the_zero_shot_engine_needs_no_model_and_sends_its_options() throws {
        let model = model()
        #expect(model.covariateList == ["temp", "ws"])
        model.normaliseEngine = "chronos"
        #expect(model.effectiveEngine == "chronos" && model.zeroShotEngine)
        // No trained model: the checkpoint is the model.
        #expect(model.trained == nil && model.canNormalise)

        var request = try #require(model.normaliseRequest())
        #expect(request.command.prefix(2) == ["deweather", "/tmp/table.csv"])
        let met = try #require(request.command.firstIndex(of: "--met-vars"))
        #expect(request.command[met + 1] == "temp,ws")
        let method = try #require(request.command.firstIndex(of: "--method"))
        #expect(request.command[method + 1] == "deweather")
        #expect(request.command.contains("--n-samples") && request.command.contains("8"))
        #expect(!request.command.contains("--model-path"))
        #expect(request.record.engine == "chronos" && request.record.samples == 8)

        model.chronosMode = "icn"
        model.chronosEstimate = "paired"
        model.chronosLogTransform = true
        model.chronosGateSurprise = true
        model.chronosSurpriseTau = 0.5
        model.chronosPairing = "rank"
        model.chronosPointEstimate = "quantile_mean"
        model.chronosDebiasResidual = true
        model.chronosDevice = "mps"
        model.chronosModelPath = "/tmp/adapted"
        request = try #require(model.normaliseRequest())
        #expect(request.command[method + 1] == "icn")
        #expect(request.command.contains("--estimate"))
        #expect(request.command.contains("--log-transform"))
        #expect(request.command.contains("--surprise-tau"))
        let pairing = try #require(request.command.firstIndex(of: "--pairing"))
        #expect(request.command[pairing + 1] == "rank")
        let pointEstimate = try #require(request.command.firstIndex(of: "--point-estimate"))
        #expect(request.command[pointEstimate + 1] == "quantile_mean")
        #expect(request.command.contains("--debias"))
        #expect(request.command.contains("--device") && request.command.contains("mps"))
        #expect(request.command.contains("--model-path") && request.command.contains("/tmp/adapted"))
        #expect(request.record.chronosMethod == "icn" && request.record.chronosEstimate == "paired")

        // The Methods paragraph names the zero-shot estimator and the deweather
        // call, not a fitted model.
        let ran = model.methodsInfo()["ran"]
        #expect(ran?["build_model"] == nil)
        let estimatorArgs = ran?["load_estimator"]?["args"]?.arrayValue
        #expect(estimatorArgs?[3].arrayValue?.first?.stringValue == "temp")
        #expect(ran?["deweather"]?["method"]?.stringValue == "icn")
        #expect(ran?["deweather"]?["estimate"]?.stringValue == "paired")
        #expect(ran?["deweather"]?["n_samples"]?.intValue == 8)

        // Without a met covariate there is nothing to marginalise.
        model.covariates = []
        #expect(!model.canNormalise)
        #expect(model.zeroShotProblem?.0 == "Tick the meteorological covariates")
    }

    @Test func the_checkpoint_is_adapted_and_becomes_the_pages_checkpoint() throws {
        let model = model()
        model.normaliseEngine = "chronos"
        // Until a folder is named there is nowhere to write the adaptation.
        #expect(!model.canFinetune)
        #expect(model.finetuneProblem?.0 == "Choose an output folder")

        model.finetuneOutput = "/tmp/adapted"
        model.chronosDevice = "mps"
        model.chronosModelPath = "/tmp/base"
        model.finetuneMode = "full"
        model.finetuneSteps = 250
        #expect(model.canFinetune)

        let command = try #require(model.finetuneRequest())
        #expect(command.prefix(2) == ["finetune", "/tmp/table.csv"])
        let target = try #require(command.firstIndex(of: "--target"))
        #expect(command[target + 1] == "NO2")
        let met = try #require(command.firstIndex(of: "--met-vars"))
        #expect(command[met + 1] == "temp,ws")
        #expect(command.contains("--mode") && command.contains("full"))
        #expect(command.contains("--steps") && command.contains("250"))
        #expect(command.contains("--device") && command.contains("mps"))
        #expect(command.contains("--model-path") && command.contains("/tmp/base"))
        #expect(command[command.count - 2] == "--out" && command.last == "/tmp/adapted")
    }

    @Test func the_data_page_fills_a_columns_gaps_with_the_checkpoint() throws {
        let model = model()
        model.imputeColumn = "NO2"
        model.imputeMaxGap = 12
        model.chronosDevice = "cpu"
        #expect(model.canImpute)

        let command = try #require(model.imputeRequest())
        #expect(command.prefix(2) == ["impute", "/tmp/table.csv"])
        let target = try #require(command.firstIndex(of: "--target"))
        #expect(command[target + 1] == "NO2")
        #expect(command.contains("--direction") && command.contains("bidirectional"))
        let met = try #require(command.firstIndex(of: "--met-vars"))
        #expect(command[met + 1] == "temp,ws")
        #expect(command.contains("--max-gap") && command.contains("12"))
        #expect(command.contains("--device") && command.contains("cpu"))
        #expect(command.last == "imputed.csv")

        // With no meteorology ticked the fill is the checkpoint's own forecast.
        model.covariates = []
        #expect(model.imputeRequest()?.contains("--met-vars") == false)
        // A zero maximum fills every gap, so the flag is left to the engine.
        model.imputeMaxGap = 0
        #expect(model.imputeRequest()?.contains("--max-gap") == false)
    }

    @Test func the_checkpoint_is_backtested_with_its_own_quantiles() throws {
        let model = model()
        model.backtestHorizon = 72
        model.backtestStride = 24
        model.backtestCalibrate = true
        model.backtestCalibrationFrac = 0.6
        model.chronosDevice = "mps"
        #expect(model.canBacktest)

        let command = try #require(model.backtestRequest())
        #expect(command.prefix(2) == ["backtest", "/tmp/table.csv"])
        let target = try #require(command.firstIndex(of: "--target"))
        #expect(command[target + 1] == "NO2")
        let met = try #require(command.firstIndex(of: "--met-vars"))
        #expect(command[met + 1] == "temp,ws")
        #expect(command.contains("--horizon") && command.contains("72"))
        #expect(command.contains("--stride") && command.contains("24"))
        #expect(command.contains("--calibrate"))
        #expect(command.contains("--calibration-frac") && command.contains("0.6"))
        #expect(command.contains("--device") && command.contains("mps"))
        #expect(command.last == "backtest_by_lead.csv")

        // Zero leaves the checkpoint's own horizon and stride to it.
        model.backtestHorizon = 0
        model.backtestStride = 0
        model.backtestCalibrate = false
        let plain = try #require(model.backtestRequest())
        #expect(!plain.contains("--horizon") && !plain.contains("--stride"))
        #expect(!plain.contains("--calibrate"))
    }

    @Test func the_transport_page_clusters_trajectories_with_its_settings() throws {
        let model = model()
        #expect(!model.canCluster)
        #expect(model.clusterProblem?.0 == "Choose the trajectory files")

        model.clusterTdumps = "/data/tdump_*"
        model.clusterMetric = "angle"
        model.clusterUseRust = true
        model.clusterCount = 4
        model.clusterMinHours = 48
        #expect(model.canCluster)

        let command = try #require(model.clusterRequest())
        #expect(command.prefix(2) == ["cluster-trajectories", "--tdumps"])
        let tdumps = try #require(command.firstIndex(of: "--tdumps"))
        #expect(command[tdumps + 1] == "/data/tdump_*")
        #expect(command.contains("--metric") && command.contains("angle"))
        #expect(command.contains("--backend") && command.contains("rust"))
        #expect(command.contains("--n-clusters") && command.contains("4"))
        #expect(command.contains("--min-hours") && command.contains("48"))
        let series = try #require(command.firstIndex(of: "--series"))
        #expect(command[series + 1] == "/tmp/table.csv")
        let value = try #require(command.firstIndex(of: "--value-col"))
        #expect(command[value + 1] == "NO2")
        #expect(command[command.count - 2] == "--out" && command.last == "clusters")

        // The Euclidean path has no Rust kernel; zero counts and lengths are
        // left to the engine's elbow and shortest-path defaults.
        model.clusterMetric = "euclidean"
        model.clusterCount = 0
        model.clusterMinHours = 0
        let plain = try #require(model.clusterRequest())
        #expect(!plain.contains("--backend"))
        #expect(!plain.contains("--n-clusters"))
        #expect(!plain.contains("--min-hours"))

        // With no target on the table there is nothing to summarise within a group.
        model.target = ""
        #expect(model.clusterRequest()?.contains("--series") == false)
    }

    @Test func the_cluster_page_shapes_paths_and_dates_its_target() throws {
        let model = model()
        model.clusterTdumps = "/data/tdump_*"
        model.clusterSite = "MY1"
        model.clusterMaxClusters = 8
        model.clusterPoints = 36
        model.clusterZScale = 2.5

        let shaped = try #require(model.clusterRequest())
        let site = try #require(shaped.firstIndex(of: "--site"))
        #expect(shaped[site + 1] == "MY1")
        #expect(shaped.contains("--max-clusters") && shaped.contains("8"))
        #expect(shaped.contains("--n-points") && shaped.contains("36"))
        let z = try #require(shaped.firstIndex(of: "--z-scale"))
        #expect(shaped[z + 1] == "2.5")
        // No target summary yet, so the series' date and tolerance stay off.
        #expect(!shaped.contains("--tolerance") && !shaped.contains("--date-col"))

        model.clusterDateCol = "time"
        model.clusterTolerance = "30min"
        let dated = try #require(model.clusterRequest())
        let date = try #require(dated.firstIndex(of: "--date-col"))
        #expect(dated[date + 1] == "time")
        let tolerance = try #require(dated.firstIndex(of: "--tolerance"))
        #expect(dated[tolerance + 1] == "30min")

        // An untouched shape row asks for none of it.
        model.clusterSite = ""
        model.clusterMaxClusters = 0
        model.clusterPoints = 0
        model.clusterZScale = 0
        let plain = try #require(model.clusterRequest())
        #expect(!plain.contains("--site") && !plain.contains("--max-clusters"))
        #expect(!plain.contains("--n-points") && !plain.contains("--z-scale"))
    }

    @Test func the_inversion_page_names_its_panel_schema_and_spatial_penalty() throws {
        let model = model()
        #expect(model.invertRequest() == nil)

        model.footprintSpecs = "MY1=/f/MY1.nc\nBJ=/f/BJ.nc"
        model.transportSeries = "/tmp/series.csv"
        let plain = try #require(model.invertRequest())
        #expect(plain.prefix(3) == ["invert-footprints", "--footprint", "MY1=/f/MY1.nc"])
        #expect(plain.contains("BJ=/f/BJ.nc"))
        #expect(!plain.contains("--date-col") && !plain.contains("--region-cols"))
        #expect(!plain.contains("--spatial-alpha") && !plain.contains("--n-bootstrap"))
        #expect(plain[plain.count - 2] == "--out" && plain.last == "inversion")

        model.invertDateCol = "time"
        model.invertUnitCol = "site"
        model.invertValueCol = "conc"
        model.invertRegionCols = "x,y"
        model.invertSpatialAlpha = 0.3
        model.invertSpatialScaleKm = 250
        model.invertBootstraps = 200
        model.invertSeed = 11
        let command = try #require(model.invertRequest())
        for (flag, value) in [
            ("--date-col", "time"), ("--unit-col", "site"), ("--value-col", "conc"),
            ("--region-cols", "x,y"), ("--spatial-alpha", "0.3"),
            ("--spatial-scale-km", "250.0"), ("--n-bootstrap", "200"),
            ("--seed", "11"),
        ] {
            let at = try #require(command.firstIndex(of: flag))
            #expect(command[at + 1] == value)
        }
    }

    @Test func the_met_features_call_carries_the_pages_physics_dials() throws {
        let model = model()
        #expect(model.metFeaturesParams(includeMemory: false) == nil)

        model.sourcePath = "/tmp/source.csv"
        let plain = try #require(model.metFeaturesParams(includeMemory: false))
        #expect(plain["path"] == .string("/tmp/source.csv"))
        #expect(plain["include_memory"] == .bool(false))
        // The engine's own defaults are not sent: group unset, tau 12, unit auto.
        #expect(plain["group_col"] == nil)
        #expect(plain["residence_tau_hours"] == nil)
        #expect(plain["temp_unit"] == nil)

        model.metFeatureGroup = "site"
        model.metFeatureTau = 24
        model.metFeatureTempUnit = "K"
        let tuned = try #require(model.metFeaturesParams(includeMemory: true))
        #expect(tuned["include_memory"] == .bool(true))
        #expect(tuned["group_col"] == .string("site"))
        #expect(tuned["residence_tau_hours"] == .double(24))
        #expect(tuned["temp_unit"] == .string("K"))
    }

    @Test func the_separability_check_reports_a_nonlinear_bound_when_asked() throws {
        let model = model()
        #expect(model.diagnoseParams() == nil)

        model.runArchive = "/runs/run"
        model.normalisedPath = "/runs/normalised.csv"
        let plain = try #require(model.diagnoseParams())
        #expect(plain["run"] == .string("/runs/run"))
        #expect(plain["result"] == .string("/runs/normalised.csv"))
        #expect(plain["met_cols"] == .array([.string("temp"), .string("ws")]))
        // The page asks for the nonlinear bound by default; seed 0 is the engine's.
        #expect(plain["no_nonlinear"] == .bool(false))
        #expect(plain["seed"] == nil)

        model.separabilityNonlinear = false
        model.separabilitySeed = 7
        let linear = try #require(model.diagnoseParams())
        #expect(linear["no_nonlinear"] == .bool(true))
        #expect(linear["seed"] == .int(7))
    }

    @Test func the_report_page_lays_a_finished_result_out_for_print() throws {
        let model = model()
        // The fixture's placeholder table would offer the polar, rose and
        // cycle kinds of its own; this test is about the results.
        model.tablePath = nil
        #expect(model.availableFigureKinds.isEmpty)
        #expect(!model.canFigure && model.figureRequest() == nil)

        model.normalisedPath = "/runs/normalised.csv"
        model.decompositionPath = "/runs/decomposition.csv"
        model.imputePath = "/runs/imputed.csv"
        #expect(model.availableFigureKinds == ["normalise", "decomposition", "imputation"])

        // A kind from a session that has no matching result falls back to the first one.
        model.figureKind = "clusters"
        #expect(model.effectiveFigureKind == "normalise")

        model.figureKind = "normalise"
        model.figurePreset = "nature"
        model.figureWidth = 89
        model.figureFormat = "svg"
        let command = try #require(model.figureRequest())
        #expect(command.prefix(2) == ["figure", "/runs/normalised.csv"])
        #expect(command.contains("--kind") && command.contains("normalise"))
        #expect(command.contains("--preset") && command.contains("nature"))
        #expect(command.contains("--format") && command.contains("svg"))
        let width = try #require(command.firstIndex(of: "--width-mm"))
        #expect(command[width + 1] == "89.0")
        #expect(command[command.count - 2] == "--out" && command.last == "figure.svg")

        // Zero takes the guide's suggested column.
        model.figureWidth = 0
        #expect(model.figureRequest()?.contains("--width-mm") == false)

        // The cluster figure reads the four tables the cluster job wrote.
        model.clusterCentroidsPath = "/runs/clusters/cluster_centroids.csv"
        model.clusterSummaryPath = "/runs/clusters/cluster_summary.csv"
        model.clusterLabelsPath = "/runs/clusters/cluster_labels.csv"
        model.clusterTSVPath = "/runs/clusters/cluster_tsv.csv"
        model.figureKind = "clusters"
        #expect(model.canFigure)
        let clusters = try #require(model.figureRequest())
        #expect(clusters[1] == "/runs/clusters/cluster_centroids.csv")
        #expect(clusters.contains("--summary") && clusters.contains("/runs/clusters/cluster_summary.csv"))
        #expect(clusters.contains("--labels") && clusters.contains("/runs/clusters/cluster_labels.csv"))
        #expect(clusters.contains("--tsv") && clusters.contains("/runs/clusters/cluster_tsv.csv"))

        // Centroids without a summary cannot say how many clusters there were.
        model.clusterSummaryPath = nil
        #expect(!model.canFigure)
    }

    @Test func the_data_page_screens_the_target_and_reads_the_lag_structure() throws {
        let model = model()
        #expect(model.canScreen && model.canLag)

        model.screenNegative = "clip"
        model.screenMaxValue = 500
        model.screenFlatline = 6
        model.screenIQRRule = 3
        model.screenGroup = "ID"
        let screen = try #require(model.screenRequest())
        #expect(screen.prefix(4) == ["screen-aq", "/tmp/table.csv", "--target", "NO2"])
        let negative = try #require(screen.firstIndex(of: "--negative-action"))
        #expect(screen[negative + 1] == "clip")
        let maximum = try #require(screen.firstIndex(of: "--max-value"))
        #expect(screen[maximum + 1] == "500.0")
        #expect(screen.contains("--flatline-window") && screen.contains("6"))
        #expect(screen.contains("--iqr-multiplier") && screen.contains("3.0"))
        #expect(screen.contains("--met-bounds"))
        let group = try #require(screen.firstIndex(of: "--group-col"))
        #expect(screen[group + 1] == "ID")
        #expect(screen[screen.count - 2] == "--out" && screen.last == "screen")

        // Zero turns a check off; an empty group screens the table as one series.
        model.screenMaxValue = 0
        model.screenFlatline = 0
        model.screenIQRRule = 0
        model.screenMetBounds = false
        model.screenGroup = ""
        let plain = try #require(model.screenRequest())
        #expect(!plain.contains("--max-value") && !plain.contains("--iqr-multiplier"))
        #expect(!plain.contains("--met-bounds") && !plain.contains("--group-col"))
        #expect(plain.contains("--no-flatline"))

        model.lagDriver = "temp"
        model.lagMaxLag = 24
        model.lagPrewhiten = false
        let lag = try #require(model.lagRequest())
        #expect(lag.prefix(4) == ["lag", "/tmp/table.csv", "--target", "NO2"])
        let driver = try #require(lag.firstIndex(of: "--driver"))
        #expect(lag[driver + 1] == "temp")
        #expect(lag.contains("--max-lag") && lag.contains("24"))
        #expect(lag.contains("--no-prewhiten"))
        #expect(lag[lag.count - 2] == "--out" && lag.last == "lag")

        model.lagDriver = ""
        model.lagPrewhiten = true
        let plainLag = try #require(model.lagRequest())
        #expect(!plainLag.contains("--driver") && plainLag.contains("--prewhiten"))
        #expect(!plainLag.contains("--no-prewhiten"))
    }

    @Test func a_non_default_timestamp_column_and_a_yaml_config_reach_the_jobs() throws {
        let model = model()
        model.table = try numericTable(["timestamp", "NO2", "ws", "temp"])
        #expect(model.tableDateColumn == "timestamp")
        model.eventsMethod = "jepa"
        let events = try #require(model.eventsRequest())
        let date = try #require(events.firstIndex(of: "--date-col"))
        #expect(events[date + 1] == "timestamp")

        // An explicit choice wins over the detected name.
        model.dateColumn = "time"
        #expect(model.tableDateColumn == "time")
        let lag = try #require(model.lagRequest())
        #expect(lag.contains("--date-col") && lag.contains("time"))

        // A separate time-of-day column does not displace the date column.
        model.dateColumn = ""
        model.table = try numericTable(["time", "date", "NO2", "ws", "temp"])
        #expect(model.tableDateColumn == "date")
        let plain = try #require(model.lagRequest())
        #expect(!plain.contains("--date-col"))

        // A config is appended only where the CLI reads one.
        model.configPath = " /tmp/run.yaml "
        let withConfig = model.optionsForRun(events)
        #expect(withConfig.suffix(2) == ["--config", "/tmp/run.yaml"])
        #expect(Array(withConfig.dropLast(2)) == events)
        let screen = model.optionsForRun(["screen-aq", "/tmp/table.csv"])
        #expect(!screen.contains("--config"))
        model.configPath = ""
        #expect(model.optionsForRun(events) == events)
    }

    @Test func chronos_attributes_a_meteorological_split_in_context() throws {
        let model = model()
        model.decomposeMethod = "meteorology"
        model.decomposeEngine = "chronos"
        #expect(model.decomposeChronos && model.decomposeNamesPlayers)
        #expect(!model.decompositionDraws)

        var command = try #require(model.decomposeRequest())
        #expect(command.first == "icn-decompose")
        #expect(command.contains("--target") && command.contains("NO2"))
        let met = try #require(command.firstIndex(of: "--met-vars"))
        #expect(command[met + 1] == "temp,ws")
        #expect(command.contains("--include-diagnostics"))
        #expect(command.contains("--estimate") && command.contains("level"))
        #expect(!command.contains("--method"))

        model.decomposeEstimate = "paired"
        model.decomposeGroups = "Wind=ws;Thermo=temp"
        model.decomposeInteractions = true
        command = try #require(model.decomposeRequest())
        #expect(command.contains("--groups") && command.contains("Wind=ws;Thermo=temp"))
        #expect(command.contains("--interactions"))
        #expect(command.contains("--estimate") && command.contains("paired"))

        // A world-model backend no longer hides the in-context split's players.
        model.backend = "world_model"
        #expect(model.decomposeChronos && model.decomposeNamesPlayers)
        #expect(model.decomposeRequest() != nil)
    }

    @Test func only_monte_carlo_sends_a_number_of_draws() throws {
        let model = model()
        model.trained = TrainedModel(runPath: "/tmp/model.joblib", settings: model.fitSettings)
        model.samples = 40
        #expect(
            model.normaliseEngines
                == [
                    "standard", "chronos", "mc", "dml", "crossfit", "ox", "regime",
                    "path", "tracer", "simex",
                ])

        var request = try #require(model.normaliseRequest())
        #expect(!request.command.contains("--n-samples"))
        #expect(!request.command.contains("--method"))
        var step = model.methodsInfo()["ran"]?["normalise"]
        #expect(step?["method"] == nil && step?["n_samples"] == nil)

        model.normaliseEngine = "mc"
        request = try #require(model.normaliseRequest())
        let method = try #require(request.command.firstIndex(of: "--method"))
        #expect(
            Array(request.command[method..<(method + 4)])
                == ["--method", "mc", "--n-samples", "40"])
        #expect(request.record.engine == "mc" && request.record.modelRun == "/tmp/model.joblib")
        step = model.methodsInfo()["ran"]?["normalise"]
        #expect(step?["method"]?.stringValue == "mc")
        #expect(step?["n_samples"]?.intValue == 40)

        model.decomposeMethod = "emission"
        #expect(!model.decompositionDraws)
        model.decomposeMethod = "meteorology"
        #expect(model.decompositionDraws)
    }

    @Test func the_fast_track_sends_its_integration_method_and_strata() throws {
        let model = model()
        model.trained = TrainedModel(runPath: "/tmp/model.joblib", settings: model.fitSettings)
        #expect(model.effectiveIntegration == "auto")
        model.normaliseIntegration = "fast"
        model.normaliseStrata = 96
        model.normaliseAnchors = 0
        let request = try #require(model.normaliseRequest())
        let method = try #require(request.command.firstIndex(of: "--method"))
        #expect(request.command[method + 1] == "fast")
        let strata = try #require(request.command.firstIndex(of: "--n-strata"))
        #expect(request.command[strata + 1] == "96")
        #expect(request.record.integration == "fast" && request.record.strata == 96)
        let step = model.methodsInfo()["ran"]?["normalise"]
        #expect(step?["method"]?.stringValue == "fast")
        #expect(step?["n_strata"]?.intValue == 96)
        let anchors = try #require(request.command.firstIndex(of: "--n-anchors"))
        #expect(request.command[anchors + 1] == "0" && request.record.anchors == 0)
        #expect(step?["n_anchors"]?.intValue == 0)

        // Exact quadrature belongs to a world model, which this tree model is not.
        model.normaliseIntegration = "exact"
        #expect(model.effectiveIntegration == "auto")
        let plain = try #require(model.normaliseRequest())
        #expect(!plain.command.contains("--method"))
    }

    @Test func the_world_model_takes_no_calendar_hyperparameters_or_selection() throws {
        let model = model()
        // Settings left unusable on a tree backend do not hold the world model back.
        model.lightgbm.learningRateMax = 0.001
        model.timeVariables = []
        model.backend = FitSettings.worldModel
        #expect(model.canFit && model.trainingIsDefault)
        #expect(model.canDecompose)
        model.decomposeMethod = "meteorology"
        #expect(!model.decompositionDraws)

        model.timeVariables = ["hour"]
        let fit = model.fitSettings
        #expect(fit.predictors == ["temp", "ws"] && fit.modelConfig.isEmpty)
        #expect(fit.options.prefix(2) == ["--backend", "world_model"])
        #expect(!fit.options.contains("--model-config"))
        #expect(fit.summary(.english) == "World model (fast track)")

        model.trained = TrainedModel(runPath: "/tmp/model.joblib", settings: fit)
        // Choices made for a tree model give way to what this one can do.
        model.normaliseEngine = "mc"
        model.resampleOverrides["temp"] = false
        #expect(model.normaliseEngines == ["standard", "chronos"])
        #expect(model.effectiveEngine == "standard")
        #expect(model.resamplesAllTogether)
        #expect(model.resampleList == ["temp", "ws"])
        let request = try #require(model.normaliseRequest())
        #expect(
            request.command == [
                "normalise", "/tmp/model.joblib", "--seed", "7654321",
                "--out", "normalised.csv", "--run-path", "run",
            ])
        let ran = model.methodsInfo()["ran"]
        #expect(ran?["build_model"]?["backend"]?.stringValue == "world_model")
        #expect(
            ran?["normalise"]?["variables_resample"]?.arrayValue?.compactMap(\.stringValue)
                == ["temp", "ws"])

        // Back on a tree backend DML returns, and the saved world model stays as it is.
        model.backend = "lightgbm"
        model.restoreTrainingDefaults()
        #expect(
            model.normaliseEngines
                == [
                    "standard", "chronos", "dml", "crossfit", "ox", "regime",
                    "path", "tracer", "simex",
                ])
        model.normaliseEngine = "dml"
        #expect(model.effectiveEngine == "dml" && !model.resamplesAllTogether)
        #expect(model.resampleList == ["ws"])
    }

    @Test func a_world_model_archive_rules_out_the_uncertainty_step() throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-archive-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        for backend in ["world_model", "lightgbm"] {
            try Data(#"{"config":{"backend":"\#(backend)"}}"#.utf8)
                .write(to: folder.appendingPathComponent("\(backend).meta.json"))
        }

        let model = model()
        model.chooseRun(folder.appendingPathComponent("world_model.joblib").path)
        #expect(model.uncertaintyUnavailable)
        model.chooseRun(folder.appendingPathComponent("lightgbm.joblib").path)
        #expect(model.runArchiveBackend == "lightgbm" && !model.uncertaintyUnavailable)
        // Without a sidecar the engine is left to judge.
        model.chooseRun(folder.appendingPathComponent("other.joblib").path)
        #expect(model.runArchiveBackend == nil && !model.uncertaintyUnavailable)
    }

    @Test func cross_validation_takes_the_backend_but_not_the_split() throws {
        let model = model()
        model.timeVariables = ["hour"]
        model.lightgbm.trials = 7
        model.split.method = "random"
        model.split.trainFraction = 0.6
        let options = model.fitSettings.cvOptions
        #expect(options.prefix(2) == ["--backend", "lightgbm"])
        #expect(options.contains("--seed"))
        #expect(!options.contains("--split-method"))
        #expect(!options.contains("--train-fraction"))
        let flag = try #require(options.firstIndex(of: "--model-config"))
        let config = try json(options[flag + 1]).objectValue ?? [:]
        #expect(config["n_trials"] == .int(7))
    }

    @Test func a_model_of_another_revision_of_the_table_is_stale() {
        let model = model()
        model.trained = TrainedModel(
            runPath: "/tmp/model.joblib", settings: model.fitSettings,
            tableRevision: model.tableRevision)
        #expect(!model.modelIsStale)
        model.tableRevision += 1
        #expect(model.modelIsStale)
    }

    @Test func the_fold_r2_median_and_the_split_gap_are_measured() throws {
        let model = model()
        let raw = try json("""
        {"path":"/tmp/cv_scores.csv","rows":4,"shown":4,"x":[],
         "columns":{"R2":[0.9,0.88,0.86,0.84],"RMSE":[1,1,1,1]}}
        """)
        model.cvScores = try #require(SeriesPayload(raw))
        #expect(model.cvR2.count == 4)
        #expect(model.cvMedianR2 == 0.87)
        model.trained = TrainedModel(
            runPath: "/tmp/model.joblib", settings: model.fitSettings,
            tableRevision: model.tableRevision)
        let testing = try #require(
            FitStatistic(["set": .string("testing"), "R2": .double(0.99)]))
        model.fitStatistics = [testing]
        #expect(model.cvFlattersModel)
    }

    @Test func the_statistics_a_training_writes_are_read_by_split() throws {
        let rows = try json(
            #"[{"set":"training","n":450,"R2":0.99,"RMSE":0.4,"MB":0.0},"#
                + #"{"set":"testing","n":150,"R2":0.91,"RMSE":1.2,"MB":-0.1}]"#)
        let model = model()
        model.fitStatistics =
            rows.arrayValue?.compactMap(\.objectValue).compactMap(FitStatistic.init) ?? []
        #expect(model.statistic("testing")?.rows == 150)
        #expect(model.statistic("testing")?.r2 == 0.91)
        #expect(model.statistic("training")?.rmse == 0.4)
    }

    @Test func the_ox_engine_sends_its_species_columns_and_unit() throws {
        let model = model()
        model.table = try numericTable(["O3", "NO2", "NO", "t2m", "ws"])
        model.oxO3Column = "O3"
        model.oxNO2Column = "NO2"
        model.oxNOColumn = ""
        model.oxUnit = "ppb"
        model.normaliseEngine = "ox"
        #expect(model.canNormalise)
        // The chemistry engines resample the meteorological covariates, as the
        // Qt window passes them, and take their values from the table itself.
        #expect(model.normalisePredictors == ["temp", "ws"])
        let request = try #require(model.normaliseRequest())
        #expect(request.command.prefix(2) == ["normalise-ox", "/tmp/table.csv"])
        let no = try #require(request.command.firstIndex(of: "--no-col"))
        #expect(request.command[no + 1] == "none")
        let unit = try #require(request.command.firstIndex(of: "--unit"))
        #expect(request.command[unit + 1] == "ppb")
        let backend = try #require(request.command.firstIndex(of: "--backend"))
        #expect(request.command[backend + 1] == "lightgbm")
        #expect(request.command.contains("--method"))
        #expect(request.command.contains("--model-config"))
        #expect(!request.command.contains("--run-path"))
        #expect(request.record.modelRun == nil && request.record.engine == "ox")
        #expect(request.record.oxO3 == "O3" && request.record.oxNO == nil)
        #expect(request.record.precursors == nil)

        let info = model.methodsInfo()
        #expect(info["target"]?.stringValue == "O3")
        #expect(info["ran"]?["normalise_ox_frame"] != nil)
        #expect(info["ran"]?["build_model"] == nil)
    }

    @Test func the_regime_engine_conditions_on_the_ticked_precursors() throws {
        let model = model()
        model.table = try numericTable(["O3", "NO2", "NO", "CO", "t2m", "ws"])
        model.normaliseEngine = "regime"
        model.regimePrecursors = []
        #expect(!model.canNormalise)
        #expect(model.chemistryProblem != nil)

        model.regimePrecursors = ["CO", "NO"]
        #expect(model.orderedPrecursors == ["NO", "CO"])
        #expect(model.canNormalise)
        let request = try #require(model.normaliseRequest())
        #expect(request.command.prefix(2) == ["normalise-regime", "/tmp/table.csv"])
        let target = try #require(request.command.firstIndex(of: "--target"))
        #expect(request.command[target + 1] == "NO2")
        let precursors = try #require(request.command.firstIndex(of: "--precursors"))
        #expect(request.command[precursors + 1] == "NO,CO")
        #expect(request.record.precursors == ["NO", "CO"])
        #expect(
            model.methodsInfo()["ran"]?["normalise_regime_frame"]?["args"]?
                .arrayValue?.count == 3)
    }

    @Test func a_new_table_seeds_the_ox_columns_and_the_usual_precursors() throws {
        let model = model()
        model.table = try numericTable(["O3", "NO2", "NO", "CO", "SO2", "t2m"])
        model.oxO3Column = ""
        model.oxNO2Column = ""
        model.oxNOColumn = ""
        model.regimePrecursors = []
        model.ensureChemistryColumns()
        #expect(model.oxO3Column == "O3" && model.oxNO2Column == "NO2")
        #expect(model.regimePrecursors == Set(["NO2", "NO", "CO", "SO2"]))
        // A column the table lost is dropped; the rest is kept.
        model.table = try numericTable(["O3", "NO2", "t2m"])
        model.oxNOColumn = "NO"
        model.ensureChemistryColumns()
        #expect(model.oxNOColumn.isEmpty)
        #expect(model.regimePrecursors == Set(["NO2"]))
    }

    @Test func the_dml_variance_reduction_and_block_dials_reach_the_engine() throws {
        let model = model()
        model.normaliseEngine = "dml"
        var command = try #require(model.normaliseRequest()?.command)
        #expect(!command.contains("--control-variates"))
        #expect(!command.contains("--block-mode") && !command.contains("--block-hours"))
        #expect(!command.contains("--dml-cutoff-days"))
        #expect(!command.contains("--dml-n-harmonics"))

        model.normaliseControlVariates = true
        model.normaliseBlockMode = "markov"
        model.normaliseBlockHours = 48
        model.normaliseDMLCutoffDays = 30
        model.normaliseDMLHarmonics = 2
        command = try #require(model.normaliseRequest()?.command)
        #expect(command.contains("--control-variates"))
        let block = try #require(command.firstIndex(of: "--block-mode"))
        #expect(command[block + 1] == "markov")
        let hours = try #require(command.firstIndex(of: "--block-hours"))
        #expect(command[hours + 1] == "48")
        let cutoff = try #require(command.firstIndex(of: "--dml-cutoff-days"))
        #expect(command[cutoff + 1] == "30.0")
        let harmonics = try #require(command.firstIndex(of: "--dml-n-harmonics"))
        #expect(command[harmonics + 1] == "2")
    }

    @Test func the_chemistry_engines_send_their_pairing_dials() throws {
        let model = model()
        model.table = try numericTable(["O3", "NO2", "NO", "t2m", "ws"])
        model.oxO3Column = "O3"
        model.oxNO2Column = "NO2"
        model.normaliseEngine = "ox"
        model.chemCutoffDays = 45
        model.chemSplits = 4
        model.chemLogTransform = true
        model.chemUnpaired = true
        model.chemWritePairs = true
        model.chemMethod = "crossfit"
        let command = try #require(model.normaliseRequest()?.command)
        let method = try #require(command.firstIndex(of: "--method"))
        #expect(command[method + 1] == "crossfit")
        let cutoff = try #require(command.firstIndex(of: "--cutoff-days"))
        #expect(command[cutoff + 1] == "45.0")
        let folds = try #require(command.firstIndex(of: "--n-splits"))
        #expect(command[folds + 1] == "4")
        #expect(command.contains("--log-transform"))
        #expect(command.contains("--unpaired"))
        #expect(command.contains("--ox-out") && command.contains("--nox-out"))

        model.normaliseEngine = "regime"
        model.regimePrecursors = ["NO"]
        let regime = try #require(model.normaliseRequest()?.command)
        #expect(regime.contains("--precursors-out"))
        #expect(!regime.contains("--ox-out"))
    }

    @Test func the_synthetic_control_page_names_its_backend_and_panel_schema() throws {
        let model = model()
        #expect(model.scmRequest() == nil)
        model.panelPath = "/data/panel.csv"
        model.treatedUnit = "BJ"
        model.cutoff = "2020-01-01"
        var command = try #require(model.scmRequest())
        #expect(
            command.prefix(6)
                == ["scm", "/data/panel.csv", "--treated", "BJ", "--cutoff", "2020-01-01"])
        let backend = try #require(command.firstIndex(of: "--backend"))
        #expect(command[backend + 1] == "ascm")
        #expect(!command.contains("--donors"))

        model.scmBackend = "deweathered"
        model.scmDonors = "SH,SZ"
        model.scmDateCol = "day"
        model.scmUnitCol = "city"
        model.scmOutcomeCol = "pm25"
        model.scmCovariates = "ws,temp"
        model.scmResampleVars = "ws"
        model.scmDeweatherMethod = "crossfit"
        command = try #require(model.scmRequest())
        #expect(command[backend + 1] == "deweathered")
        let donors = try #require(command.firstIndex(of: "--donors"))
        #expect(command[donors + 1] == "SH,SZ")
        #expect(command.contains("--date-col") && command.contains("day"))
        #expect(command.contains("--covariates") && command.contains("ws,temp"))
        #expect(command.contains("--resample-vars") && command.contains("ws"))
        let method = try #require(command.firstIndex(of: "--deweather-method"))
        #expect(command[method + 1] == "crossfit")

        // The transport backend reads its exposure column; the chronos one its checkpoint.
        model.scmBackend = "transport"
        model.scmSpilloverColumn = "exposure"
        command = try #require(model.scmRequest())
        let exposure = try #require(command.firstIndex(of: "--spillover-exposure"))
        #expect(command[exposure + 1] == "exposure")
        #expect(!command.contains("--resample-vars"))
        model.scmBackend = "chronos"
        model.chronosModelPath = "/tmp/adapted"
        command = try #require(model.scmRequest())
        #expect(command.contains("--model-path") && command.contains("/tmp/adapted"))

        // The JEPA backend has no default meteorology: the covariates flag
        // carries the columns for the fit, and the checks send them as
        // met_cols until the field names at least one.
        model.scmBackend = "jepa"
        model.scmCovariates = "ws, temp"
        command = try #require(model.scmRequest())
        #expect(command.contains("--covariates") && command.contains("ws, temp"))
        let jepa = try #require(model.scmPlaceboParams())
        #expect(jepa["backend"] == .string("jepa"))
        #expect(jepa["met_cols"] == .array([.string("ws"), .string("temp")]))
        model.scmCovariates = ""
        #expect(model.scmPlaceboParams() == nil)

        // mlscm's AutoML dials reach the job and its refits. A zero budget
        // sends nothing, so an unconfigured fit keeps the engine's defaults;
        // the FLAML budget rides as the model config, while LightGBM takes
        // its own config keys and gets only the backend switch.
        model.scmBackend = "mlscm"
        command = try #require(model.scmRequest())
        #expect(!command.contains("--ml-backend") && !command.contains("--model-config"))
        model.scmMLBackend = "lightgbm"
        model.scmMLBudget = 80
        command = try #require(model.scmRequest())
        let mlBackend = try #require(command.firstIndex(of: "--ml-backend"))
        #expect(command[mlBackend + 1] == "lightgbm")
        #expect(!command.contains("--model-config"))
        model.scmMLBackend = "flaml"
        command = try #require(model.scmRequest())
        let config = try #require(command.firstIndex(of: "--model-config"))
        #expect(command[config + 1].contains("\"max_iter\": 80"))
        let ml = try #require(model.scmPlaceboParams())
        #expect(ml["ml_backend"] == .string("flaml"))
        #expect(ml["ml_budget"] == .int(80))

        // The Bayesian fit's draws ride on its own backend; the default
        // 1000 sends nothing. Its refit checks stay off — each one would
        // re-run the sampler — while the embedding ranking and the donor
        // layout never refit and stay available.
        model.scmBackend = "bayes"
        model.scmBayesDraws = 1000
        command = try #require(model.scmRequest())
        #expect(command[backend + 1] == "bayes")
        #expect(!command.contains("--draws"))
        model.scmBayesDraws = 400
        command = try #require(model.scmRequest())
        let draws = try #require(command.firstIndex(of: "--draws"))
        #expect(command[draws + 1] == "400")
        #expect(model.scmPlaceboParams() == nil)
        #expect(model.scmAllParams() == nil)
        #expect(model.scmLooParams() == nil)
        #expect(model.scmUncertaintyParams() == nil)
        #expect(model.scmSimilarityParams() != nil)
    }

    @Test func the_benchmark_dials_reach_the_generator() throws {
        let model = model()
        #expect(model.benchmarkRequest(evaluate: true) == nil)
        var command = try #require(model.benchmarkRequest())
        #expect(
            command.prefix(5) == ["benchmark", "--family", "F1_additive", "--n-days", "180"])
        #expect(!command.contains("--interaction-lambda"))

        model.benchFamily = "F6_interaction_dial"
        model.benchLambda = 0.8
        model.benchFloorQuantile = 0.05
        model.benchEventStartDay = 60
        model.benchEventDurationDays = 30
        model.benchEventReductionPct = 25
        model.benchTrendPct = -2
        model.benchNoiseSD = 1.5
        model.benchSeed = 7
        model.benchStartDate = "2024-03-01"
        model.benchFrequency = "30min"
        command = try #require(model.benchmarkRequest())
        #expect(command.contains("--start-date") && command.contains("2024-03-01"))
        #expect(command.contains("--freq") && command.contains("30min"))
        #expect(command.contains("--interaction-lambda") && command.contains("0.8"))
        #expect(command.contains("--floor-clip-quantile") && command.contains("0.05"))
        #expect(command.contains("--event-start-day") && command.contains("60"))
        #expect(command.contains("--event-duration-days") && command.contains("30"))
        #expect(command.contains("--event-reduction-pct") && command.contains("25.0"))
        #expect(command.contains("--trend-pct-per-year") && command.contains("-2.0"))
        #expect(command.contains("--noise-sd") && command.contains("1.5"))
        #expect(command.contains("--seed") && command.contains("7"))
        #expect(!command.contains("--evaluate"))

        model.normalisedPath = "/runs/normalised.csv"
        let scored = try #require(model.benchmarkRequest(evaluate: true))
        #expect(scored.contains("--evaluate") && scored.contains("/runs/normalised.csv"))
        let col = try #require(scored.firstIndex(of: "--col"))
        #expect(scored[col + 1] == "normalised")
        #expect(scored.contains("--shuffle-control"))
        model.benchShuffle = false
        #expect(model.benchmarkRequest(evaluate: true)?.contains("--shuffle-control") == false)
    }

    @Test func the_world_benchmark_reads_the_families_or_the_sweep() throws {
        let model = model()
        model.benchWMMethods = "  "
        #expect(model.worldBenchmarkParams() == nil)

        model.benchWMMethods = " raw_linear, separable_wm "
        var params = try #require(model.worldBenchmarkParams())
        #expect(params["methods"] == .string("raw_linear, separable_wm"))
        #expect(params["n_days"] == .int(45))
        #expect(params["n_samples"] == .int(80))
        #expect(params["noise_sd"] == .double(1.2))
        #expect(
            params["families"]
                == .string(
                    "F1_additive, F2_multiplicative, F3_titration, F4_nonstationary, F5_transport, F6_interaction_dial"
                ))
        #expect(params["sweep"] == nil && params["lambdas"] == nil)
        #expect(params["seed"] == nil)

        // The dials reach the harness trimmed, and a tuned seed is sent only
        // when it is positive.
        model.benchWMDays = 60
        model.benchWMSamples = 120
        model.benchWMNoise = 0.8
        model.benchWMSeed = 9
        model.benchWMFamilies = " F1_additive "
        params = try #require(model.worldBenchmarkParams())
        #expect(params["n_days"] == .int(60))
        #expect(params["n_samples"] == .int(120))
        #expect(params["noise_sd"] == .double(0.8))
        #expect(params["seed"] == .int(9))
        #expect(params["families"] == .string("F1_additive"))

        // Sweep mode swaps the families for the F6 coupling strengths.
        model.benchWMKind = "sweep"
        model.benchWMLambdas = " 0, 0.5 "
        params = try #require(model.worldBenchmarkParams())
        #expect(params["sweep"] == .bool(true))
        #expect(params["lambdas"] == .string("0, 0.5"))
        #expect(params["families"] == nil)
        model.benchWMLambdas = "  "
        #expect(model.worldBenchmarkParams()?["lambdas"] == nil)
    }

    @Test func the_chronos_dependence_and_attention_read_the_table_and_the_model() throws {
        let model = model()
        #expect(model.chronosPDPParams() != nil)
        model.tablePath = nil
        #expect(model.chronosPDPParams() == nil)
        #expect(model.chronosAttentionParams() == nil)
        model.tablePath = "/data/table.csv"
        model.target = ""
        #expect(model.chronosPDPParams() == nil)
        model.target = "PM2.5"
        model.covariates = ["ws", "temp"]
        model.dateColumn = "time"
        var pdp = try #require(model.chronosPDPParams())
        #expect(pdp["path"] == .string("/data/table.csv"))
        #expect(pdp["target"] == .string("PM2.5"))
        #expect(pdp["date_col"] == .string("time"))
        #expect(pdp["grid_points"] == .int(25))
        #expect(pdp["n_anchors"] == .int(8))
        #expect(pdp["quantile_range"] == .string("0.01,0.99"))
        #expect(pdp["vars"] == nil && pdp["horizon"] == nil && pdp["past_only"] == nil)
        #expect(pdp["met_vars"] == .array([.string("temp"), .string("ws")]))
        #expect(
            pdp["device"] == nil && pdp["context_length"] == nil
                && pdp["prediction_length"] == nil && pdp["model_path"] == nil)

        // The dials reach the estimator trimmed; the estimator settings come
        // from the Model page's Chronos display.
        model.covariates = ["t2m", "ws"]
        model.chronosPDPVars = " t2m , ws "
        model.chronosPDPAnchors = 3
        model.chronosPDPGrid = 12
        model.chronosPDPHorizon = 24
        model.chronosPDPRange = " 0.05,0.95 "
        model.chronosPDPPastOnly = "ws, "
        model.chronosDevice = "cpu"
        model.chronosContextLength = 128
        model.chronosPredictionLength = 24
        model.chronosModelPath = "/models/chronos"
        pdp = try #require(model.chronosPDPParams())
        #expect(pdp["vars"] == .array([.string("t2m"), .string("ws")]))
        #expect(pdp["met_vars"] == .array([.string("t2m"), .string("ws")]))
        #expect(pdp["past_only"] == .array([.string("ws")]))
        #expect(pdp["quantile_range"] == .string("0.05,0.95"))
        #expect(pdp["horizon"] == .int(24))
        #expect(pdp["device"] == .string("cpu"))
        #expect(pdp["context_length"] == .int(128))
        #expect(pdp["prediction_length"] == .int(24))
        #expect(pdp["model_path"] == .string("/models/chronos"))

        var attention = try #require(model.chronosAttentionParams())
        #expect(attention["anchor"] == nil && attention["horizon"] == nil)
        #expect(attention["layers"] == nil)
        #expect(attention["met_vars"] == .array([.string("t2m"), .string("ws")]))
        #expect(attention["date_col"] == .string("time"))
        model.attentionAnchor = " 2023-01-01 "
        model.attentionHorizon = 12
        model.attentionLayers = "0, 1"
        model.attentionPastOnly = "ws"
        attention = try #require(model.chronosAttentionParams())
        #expect(attention["anchor"] == .string("2023-01-01"))
        #expect(attention["horizon"] == .int(12))
        #expect(attention["layers"] == .string("0, 1"))
        #expect(attention["past_only"] == .array([.string("ws")]))
        model.attentionLayers = "all"
        #expect(model.chronosAttentionParams()?["layers"] == nil)
    }

    @Test func the_placebo_refits_every_donor_with_the_pages_panel() throws {
        let model = model()
        #expect(model.scmPlaceboParams() == nil)

        model.panelPath = "/tmp/panel.csv"
        #expect(model.scmPlaceboParams() == nil)
        model.treatedUnit = "A"
        #expect(model.scmPlaceboParams() == nil)
        model.cutoff = "2023-04-01"

        let params = try #require(model.scmPlaceboParams())
        #expect(params["path"] == .string("/tmp/panel.csv"))
        #expect(params["date_col"] == .string("date"))
        #expect(params["unit_col"] == .string("ID"))
        #expect(params["outcome_col"] == .string("value"))
        #expect(params["treated"] == .string("A"))
        #expect(params["cutoff"] == .string("2023-04-01"))
        #expect(params["backend"] == .string("ascm"))
        #expect(params["post_agg"] == .string("mean"))
        #expect(params["place"] == .string("space"))
        #expect(params["placebo_every"] == .int(7))
        // An empty donor pool lets the engine take every non-treated unit.
        #expect(params["donors"] == nil)

        model.scmDonors = "B, C"
        #expect(
            model.scmPlaceboParams()?["donors"] == .array([.string("B"), .string("C")]))

        model.scmPlaceboPlace = "time"
        model.scmPlaceboEvery = 14
        let timed = try #require(model.scmPlaceboParams())
        #expect(timed["place"] == .string("time"))
        #expect(timed["placebo_every"] == .int(14))
        #expect(timed["min_pre_period"] == .int(30))
        model.scmPlaceboMinPre = 45
        #expect(model.scmPlaceboParams()?["min_pre_period"] == .int(45))
    }

    @Test func trajectory_preprocessing_reads_the_clusters_tdump_files() throws {
        let model = model()
        #expect(model.trajectoryFeaturesParams() == nil)
        #expect(model.receptorGridParams() == nil)

        model.clusterTdumps = "/data/tdump_*"
        let features = try #require(model.trajectoryFeaturesParams())
        #expect(features["tdumps"] == .string("/data/tdump_*"))
        #expect(features["prefix"] == .string("traj_"))
        #expect(features["physics"] == .bool(true))
        #expect(features["min_hours"] == nil)
        model.trajMinHours = 24
        #expect(model.trajectoryFeaturesParams()?["min_hours"] == .double(24))
        model.trajRegionFile = "/data/regions.geojson"
        #expect(
            model.trajectoryFeaturesParams()?["region_file"]
                == .string("/data/regions.geojson"))

        // The grid also needs a target series to weight the endpoints by.
        #expect(model.receptorGridParams() == nil)
        model.receptorSeries = "/data/series.csv"
        let grid = try #require(model.receptorGridParams())
        #expect(grid["series"] == .string("/data/series.csv"))
        #expect(grid["value_col"] == .string("value"))
        #expect(grid["date_col"] == .string("date"))
        #expect(grid["method"] == .string("wcwt"))
        #expect(grid["grid_res"] == .double(0.5))
        #expect(grid["min_count"] == .int(1))
        #expect(grid["min_hours"] == .double(24))
    }

    @Test func the_footprint_matrix_reads_the_tdumps_and_the_regions() throws {
        let model = model()
        #expect(model.footprintMatrixParams() == nil)

        // A feature build needs only the tdump files; the matrix is a
        // regression on named regions, so it needs the region file too.
        model.clusterTdumps = "/data/tdump_*"
        #expect(model.trajectoryFeaturesParams() != nil)
        #expect(model.footprintMatrixParams() == nil)
        model.trajRegionFile = "/data/regions.geojson"
        let base = try #require(model.footprintMatrixParams())
        #expect(base["tdumps"] == .string("/data/tdump_*"))
        #expect(base["region_file"] == .string("/data/regions.geojson"))
        #expect(base["blh_coupled"] == .bool(true))
        #expect(base["min_hours"] == nil)
        #expect(base["decay_hours"] == nil && base["scavenging_coeff"] == nil)

        // The physics dials are optional: blank or unparsable lines leave
        // the engine's defaults in place.
        model.trajMinHours = 24
        model.footprintDecayHours = " 18 "
        model.footprintScavenging = "0.2"
        let dialed = try #require(model.footprintMatrixParams())
        #expect(dialed["min_hours"] == .double(24))
        #expect(dialed["decay_hours"] == .double(18))
        #expect(dialed["scavenging_coeff"] == .double(0.2))
        model.footprintBLHCoupled = false
        #expect(model.footprintMatrixParams()?["blh_coupled"] == .bool(false))
        model.footprintDecayHours = "soon"
        model.footprintScavenging = ""
        #expect(model.footprintMatrixParams()?["decay_hours"] == nil)
        #expect(model.footprintMatrixParams()?["scavenging_coeff"] == nil)
    }

    @Test func the_hysplit_cards_share_physics_sites_and_region_files() throws {
        let model = model()
        model.clusterTdumps = "/data/tdump_*"
        model.trajRegionFile = "/data/regions.geojson"

        // One physics block reaches every consumer. A switched-off fallback
        // is passed as null (the engine tells it from an omission); the
        // multi-scale horizons only go to the two calls that take them.
        model.physicsBLHFactor = " 0.5 "
        model.physicsMinBLH = "50"
        model.physicsFallbackOn = false
        model.physicsHorizons = true
        let build = try #require(model.trajectoryFeaturesParams())
        #expect(build["blh_factor"] == .double(0.5))
        #expect(build["min_blh_m"] == .double(50))
        #expect(build["fallback_height_m"] == .null)
        #expect(
            build["horizons_h"]
                == .array([
                    .array([.double(0), .double(12)]),
                    .array([.double(12), .double(36)]),
                    .array([.double(36), .double(72)]),
                ]))
        let footprint = try #require(model.footprintMatrixParams())
        #expect(footprint["horizons_h"] == nil)
        #expect(footprint["blh_factor"] == .double(0.5))
        model.receptorSeries = "/data/series.csv"
        let grid = try #require(model.receptorGridParams())
        #expect(grid["horizons_h"] == nil)
        #expect(grid["fallback_height_m"] == .null)

        // Extra region files become named rows; the single picker stays the
        // first file, so a session without extras keeps its legacy key.
        model.trajRegionFiles = "belt=/data/belt.geojson\n/data/north.json\n"
        let merged = try #require(model.trajectoryFeaturesParams())
        #expect(
            merged["region_files"]
                == .array([
                    .object([
                        "name": .string("regions"), "path": .string("/data/regions.geojson"),
                    ]),
                    .object([
                        "name": .string("belt"), "path": .string("/data/belt.geojson"),
                    ]),
                    .object([
                        "name": .string("north"), "path": .string("/data/north.json"),
                    ]),
                ]))
        #expect(merged["region_file"] == nil)
        model.trajRegionFiles = "belt"
        #expect(
            model.trajectoryFeaturesParams()?["region_files"]
                == .array([
                    .object([
                        "name": .string("regions"), "path": .string("/data/regions.geojson"),
                    ]),
                    .object(["name": .string("belt"), "path": .string("belt")]),
                ]))
        model.trajRegionFiles = "= /data/belt.geojson"
        #expect(model.trajectoryFeaturesParams() == nil)

        // Generation: several sites, extra heights and the diagnostic list.
        model.hysplitExec = "/opt/hysplit/hyts_std"
        model.hysplitMetDir = "/data/met"
        model.hysplitFrom = "2020-01-01"
        model.hysplitTo = "2020-01-02"
        model.hysplitLat = "41.39"
        model.hysplitLon = "2.17"
        model.hysplitSiteList = "Barcelona, 41.39, 2.17\nMadrid, 40.42, -3.70"
        model.hysplitHeights = "100, 500"
        model.hysplitDiagRH = false
        let run = try #require(model.backTrajectoryParams())
        #expect(
            run["sites"]
                == .array([
                    .object([
                        "site": .string("Barcelona"), "lat": .double(41.39),
                        "lon": .double(2.17),
                    ]),
                    .object([
                        "site": .string("Madrid"), "lat": .double(40.42), "lon": .double(-3.70),
                    ]),
                ]))
        #expect(run["lat"] == nil && run["lon"] == nil)
        #expect(run["heights_m"] == .array([.double(100), .double(500)]))
        #expect(
            run["diagnostics"]
                == .array([
                    .string("pressure"), .string("rainfall"), .string("blh"), .string("temp"),
                ]))
        #expect(run["horizons_h"] != nil)
        #expect(run["fallback_height_m"] == .null)

        // An empty site box falls back to the single lat/lon fields; a
        // duplicate name or a bad height line disables the run.
        model.hysplitSiteList = ""
        #expect(model.backTrajectoryParams()?["lat"] == .double(41.39))
        model.hysplitSiteList = "A, 1, 2\nA, 3, 4"
        #expect(model.backTrajectoryParams() == nil)
        model.hysplitSiteList = ""
        model.hysplitHeights = "100, high"
        #expect(model.backTrajectoryParams() == nil)
    }

    @Test func the_source_inversion_reads_the_matrix_and_the_series() throws {
        let model = model()
        #expect(model.sourceInversionParams() == nil)
        model.inversionMatrix = "/data/footprints.csv"
        #expect(model.sourceInversionParams() == nil)
        model.inversionSeries = "/data/site.csv"
        let base = try #require(model.sourceInversionParams())
        #expect(base["footprints"] == .string("/data/footprints.csv"))
        #expect(base["series"] == .string("/data/site.csv"))
        #expect(base["date_col"] == .string("date"))
        #expect(base["non_negative"] == .bool(true))
        #expect(base["value_col"] == nil && base["alpha"] == nil)
        #expect(base["n_bootstrap"] == nil && base["seed"] == nil)
        #expect(base["window_days"] == nil && base["step_days"] == nil)

        // The dials reach the engine trimmed; the step only means something
        // beside a window.
        model.invertDateCol = "time"
        model.inversionValueCol = " normalised "
        model.inversionAlpha = " 1,10 "
        model.inversionNonNegative = false
        model.inversionBootstraps = 40
        model.inversionSeed = 12
        model.inversionWindowDays = " 7 "
        model.inversionStepDays = "1"
        let tuned = try #require(model.sourceInversionParams())
        #expect(tuned["date_col"] == .string("time"))
        #expect(tuned["value_col"] == .string("normalised"))
        #expect(tuned["alpha"] == .string("1,10"))
        #expect(tuned["non_negative"] == .bool(false))
        #expect(tuned["n_bootstrap"] == .int(40))
        #expect(tuned["seed"] == .int(12))
        #expect(tuned["window_days"] == .double(7))
        #expect(tuned["step_days"] == .double(1))
        model.inversionWindowDays = "  "
        #expect(model.sourceInversionParams()?["window_days"] == nil)
        #expect(model.sourceInversionParams()?["step_days"] == nil)
    }

    @Test func the_hysplit_run_reads_the_receptor_dates_and_folder() throws {
        let model = model()
        #expect(model.hysplitMissingParams() == nil)
        #expect(model.backTrajectoryParams() == nil)
        model.hysplitFrom = "2020-01-01"
        model.hysplitTo = "2020-01-07"
        #expect(model.gdasFetchParams() == nil)
        model.hysplitMetDir = "/data/gdas"
        let missing = try #require(model.hysplitMissingParams())
        #expect(missing["met_dir"] == .string("/data/gdas"))
        #expect(missing["hours_back"] == .int(72))
        let fetch = try #require(model.gdasFetchParams())
        #expect(fetch["cache_dir"] == .string("/data/gdas"))
        #expect(fetch["on_missing"] == .string("warn"))

        // The run also needs the executable and the receptor coordinates.
        #expect(model.backTrajectoryParams() == nil)
        model.hysplitExec = "/opt/hysplit/exec/hyts_std"
        #expect(model.backTrajectoryParams() == nil)
        model.hysplitLat = "46.9"
        model.hysplitLon = "7.4"
        let run = try #require(model.backTrajectoryParams())
        #expect(run["hysplit_exec"] == .string("/opt/hysplit/exec/hyts_std"))
        #expect(run["lat"] == .double(46.9) && run["lon"] == .double(7.4))
        #expect(run["step_h"] == .int(6) && run["hours_back"] == .int(72))
        #expect(run["physics"] == .bool(true))
        #expect(run["work_dir"] == nil && run["min_hours"] == nil)
        model.hysplitWorkDir = "/tmp/hy"
        model.hysplitMinHours = 72
        let full = try #require(model.backTrajectoryParams())
        #expect(full["work_dir"] == .string("/tmp/hy"))
        #expect(full["min_hours"] == .int(72))
    }

    @Test func the_inference_checks_share_the_panel_and_carry_their_dials() throws {
        let model = model()
        #expect(model.scmLooParams() == nil)
        model.panelPath = "/tmp/panel.csv"
        model.treatedUnit = "A"
        model.cutoff = "2023-04-01"

        let loo = try #require(model.scmLooParams())
        #expect(loo["treated"] == .string("A") && loo["backend"] == .string("ascm"))
        // LOO is classic SCM: it takes no method or resample count.
        #expect(loo["method"] == nil && loo["B"] == nil)

        let bands = try #require(model.scmUncertaintyParams())
        #expect(bands["method"] == .string("jackknife"))
        #expect(bands["B"] == .int(200))
        model.scmUncertaintyMethod = "bootstrap"
        model.scmUncertaintyB = 500
        let boot = try #require(model.scmUncertaintyParams())
        #expect(boot["method"] == .string("bootstrap") && boot["B"] == .int(500))

        // The conformal interval reads the fit's result, not the panel.
        #expect(model.scmConformalParams() == nil)
        model.scmPath = "/tmp/scm_fit.csv"
        let conformal = try #require(model.scmConformalParams())
        #expect(conformal["path"] == .string("/tmp/scm_fit.csv"))
        #expect(conformal["cutoff"] == .string("2023-04-01"))
        #expect(conformal["n_perm"] == .int(1000))
        #expect(conformal["refit"] == nil)

        // The refitting variant reads the panel and the shared schema and
        // donors; the fit's CSV alone cannot support a re-fit per null.
        model.scmConformalRefit = true
        let refit = try #require(model.scmConformalParams())
        #expect(refit["refit"] == .bool(true))
        #expect(refit["panel"] == .string("/tmp/panel.csv"))
        #expect(refit["treated"] == .string("A"))
        #expect(refit["backend"] == .string("ascm"))
        #expect(refit["n_perm"] == .int(1000))
        model.scmConformalRefit = false

        // The event study reads the same fitted path and cutoff.
        let study = try #require(model.scmEventStudyParams())
        #expect(study["path"] == .string("/tmp/scm_fit.csv"))
        #expect(study["cutoff"] == .string("2023-04-01"))
        #expect(study["n_perm"] == nil)

        // The pre-trend test reads the same fit at the analyst's level; the
        // level is clamped to the range Qt's spin box allows.
        let pretrend = try #require(model.scmPretrendParams())
        #expect(pretrend["path"] == .string("/tmp/scm_fit.csv"))
        #expect(pretrend["cutoff"] == .string("2023-04-01"))
        #expect(pretrend["alpha"] == .double(0.05))
        model.scmPretrendAlpha = 0.01
        #expect(model.scmPretrendParams()?["alpha"] == .double(0.01))
        model.scmPretrendAlpha = 5.0
        #expect(model.scmPretrendParams()?["alpha"] == .double(0.5))

        #expect(model.scmSimilarityParams()?["treated"] == .string("A"))

        // The layout needs the coordinate columns before it can place anything.
        #expect(model.scmSpatialParams() == nil)
        model.scmLatCol = "lat"
        model.scmLonCol = "lon"
        let spatial = try #require(model.scmSpatialParams())
        #expect(spatial["lat_col"] == .string("lat") && spatial["lon_col"] == .string("lon"))

        model.scmSimilarityUnits = ["D", "B", "C", "A"]
        model.scmSimilarityKeep = 2
        model.useSimilarDonors()
        #expect(model.scmDonors == "D, B")
    }

    @Test func the_all_units_batch_takes_the_panels_own_schema() throws {
        let model = model()
        #expect(model.scmAllParams() == nil)

        model.panelPath = "/tmp/panel.csv"
        model.treatedUnit = "A"
        #expect(model.scmAllParams() == nil)
        model.cutoff = "2023-04-01"
        model.scmDateCol = "day"
        model.scmUnitCol = "site"
        model.scmOutcomeCol = "pm25"

        let params = try #require(model.scmAllParams())
        #expect(params["path"] == .string("/tmp/panel.csv"))
        #expect(params["date_col"] == .string("day"))
        #expect(params["unit_col"] == .string("site"))
        #expect(params["outcome_col"] == .string("pm25"))
        #expect(params["treated"] == .string("A"))
        #expect(params["cutoff"] == .string("2023-04-01"))
        #expect(params["backend"] == .string("ascm"))
        // The batch is not a placebo: no place or spacing dial belongs here.
        #expect(params["place"] == nil)
        #expect(params["placebo_every"] == nil)
        #expect(params["donors"] == nil)

        model.scmDonors = "B, C"
        #expect(model.scmAllParams()?["donors"] == .array([.string("B"), .string("C")]))
    }

    @Test func the_similarity_engine_and_donut_refits_need_their_inputs() throws {
        let model = model()
        model.panelPath = "/tmp/panel.csv"
        model.treatedUnit = "A"
        model.cutoff = "2023-04-01"

        // The embedding ranking reads the panel alone; switching to the JEPA
        // latent dynamics makes the meteorological columns a precondition.
        let embedding = try #require(model.scmSimilarityParams())
        #expect(embedding["method"] == .string("embedding"))
        #expect(embedding["met_cols"] == nil)
        model.scmSimilarityMethod = "jepa"
        #expect(model.scmSimilarityParams() == nil)
        model.scmCovariates = "t2m, blh"
        let jepa = try #require(model.scmSimilarityParams())
        #expect(jepa["method"] == .string("jepa"))
        #expect(jepa["met_cols"] == .array([.string("t2m"), .string("blh")]))

        // The donut refits need the coordinates and a classic engine; the
        // radii line takes the CLI's comma-separated kilometres.
        model.scmSimilarityMethod = "embedding"
        #expect(model.scmDonutParams() == nil)
        model.scmLatCol = "lat"
        model.scmLonCol = "lon"
        let donut = try #require(model.scmDonutParams())
        #expect(
            donut["radii_km"] == .array([.double(0), .double(25), .double(50), .double(100)]))
        #expect(donut["min_donors"] == .int(3))
        #expect(donut["lat_col"] == .string("lat"))
        model.scmDonutRadii = "0, 40, 80"
        model.scmDonutMinDonors = 2
        let parsed = try #require(model.scmDonutParams())
        #expect(parsed["radii_km"] == .array([.double(0), .double(40), .double(80)]))
        #expect(parsed["min_donors"] == .int(2))
        model.scmDonutRadii = ""
        #expect(
            model.scmDonutParams()?["radii_km"]
                == .array([.double(0), .double(25), .double(50), .double(100)]))
        model.scmBackend = "bayes"
        #expect(model.scmDonutParams() == nil)
        model.scmBackend = "sdid"
        #expect(model.scmDonutParams()?["backend"] == .string("sdid"))
    }

    @Test func the_donor_screen_and_panel_preparation_carry_their_dials() throws {
        let model = model()
        #expect(model.scmScreenParams() == nil)
        #expect(model.scmPrepareParams() == nil)
        model.panelPath = "/tmp/panel.csv"
        model.treatedUnit = "A"
        model.cutoff = "2023-04-01"

        // The screen is geometric: without the coordinates there is nothing
        // to measure.
        #expect(model.scmScreenParams() == nil)
        model.scmLatCol = "lat"
        model.scmLonCol = "lon"
        let screen = try #require(model.scmScreenParams())
        #expect(screen["n_sectors"] == .int(8))
        #expect(screen["min_distance_km"] == nil && screen["max_distance_km"] == nil)
        #expect(screen["exclude_sectors"] == nil)
        model.scmScreenMinKm = "5"
        model.scmScreenMaxKm = " 120 "
        model.scmScreenSectors = "N, NE"
        model.scmScreenNSectors = 6
        let cut = try #require(model.scmScreenParams())
        #expect(cut["min_distance_km"] == .double(5))
        #expect(cut["max_distance_km"] == .double(120))
        #expect(cut["exclude_sectors"] == .array([.string("N"), .string("NE")]))
        #expect(cut["n_sectors"] == .int(6))

        // The preparation rides the fit's schema and adds the coverage floor
        // and grid frequency.
        let prepare = try #require(model.scmPrepareParams())
        #expect(prepare["min_coverage"] == .double(0.65))
        #expect(prepare["freq"] == .string("D"))
        model.scmPrepareMinCoverage = 0.9
        model.scmPrepareFreq = "W"
        #expect(model.scmPrepareParams()?["min_coverage"] == .double(0.9))
        #expect(model.scmPrepareParams()?["freq"] == .string("W"))
    }

    @Test func the_honest_did_bounds_read_their_dials() throws {
        let model = model()
        #expect(model.scmHonestParams() == nil)

        // The bounds read a fitted effect path and the cutoff, nothing else.
        model.scmPath = "/tmp/scm_fit.csv"
        #expect(model.scmHonestParams() == nil)
        model.cutoff = "2023-04-01"
        let base = try #require(model.scmHonestParams())
        #expect(base["path"] == .string("/tmp/scm_fit.csv"))
        #expect(base["cutoff"] == .string("2023-04-01"))
        #expect(base["method"] == .string("relative_magnitude"))
        #expect(base["ci_level"] == .double(0.95))
        #expect(base["horizon"] == nil && base["m_grid"] == nil)

        model.scmHonestMethod = "smoothness"
        model.scmHonestCI = 0.8
        model.scmHonestHorizon = 30
        model.scmHonestGrid = "0, 0.5, soon, 1"
        let dialed = try #require(model.scmHonestParams())
        #expect(dialed["method"] == .string("smoothness"))
        #expect(dialed["ci_level"] == .double(0.8))
        #expect(dialed["horizon"] == .int(30))
        #expect(dialed["m_grid"] == .array([.double(0), .double(0.5), .double(1)]))

        // A blank grid keeps the class's own scale, and the CI level is
        // clamped to the engine's admissible range.
        model.scmHonestGrid = "  "
        #expect(model.scmHonestParams()?["m_grid"] == nil)
        model.scmHonestCI = 2.0
        #expect(model.scmHonestParams()?["ci_level"] == .double(0.999))
    }

    @Test func the_staggered_design_pairs_units_with_their_cutoffs() throws {
        let model = model()
        #expect(model.scmStaggeredParams() == nil)
        model.panelPath = "/tmp/panel.csv"
        #expect(model.scmStaggeredParams() == nil)
        model.scmStaggeredTreated = "T1, T2"
        #expect(model.scmStaggeredParams() == nil)

        // Positional cutoffs must pair one for one.
        model.scmStaggeredCutoffs = "2023-03-02"
        #expect(model.scmStaggeredParams() == nil)
        model.scmStaggeredCutoffs = "2023-03-02, 2023-04-01"
        let positional = try #require(model.scmStaggeredParams())
        #expect(positional["treated"] == .array([.string("T1"), .string("T2")]))
        #expect(positional["cutoffs"] == .array([.string("2023-03-02"), .string("2023-04-01")]))
        #expect(positional["backend"] == .string("ascm"))
        #expect(positional["include_not_yet_treated"] == .bool(false))
        #expect(positional["horizon"] == nil)

        // Named cutoffs carry their own unit and need no positional match.
        model.scmStaggeredTreated = "T2, T1"
        model.scmStaggeredCutoffs = "T1=2023-03-02, T2=2023-04-01"
        let named = try #require(model.scmStaggeredParams())
        #expect(
            named["cutoffs"]
                == .object(["T1": .string("2023-03-02"), "T2": .string("2023-04-01")]))
        model.scmStaggeredIncludeNYT = true
        model.scmStaggeredHorizon = 20
        model.scmStaggeredBackend = "sdid"
        #expect(model.scmStaggeredParams()?["include_not_yet_treated"] == .bool(true))
        #expect(model.scmStaggeredParams()?["horizon"] == .int(20))
        #expect(model.scmStaggeredParams()?["backend"] == .string("sdid"))
    }

    @Test func the_world_rollout_reads_its_window_and_what_ifs() throws {
        let model = model()
        #expect(model.worldRolloutParams() == nil)
        model.worldModelPath = "/tmp/world_model.json.gz"
        #expect(model.worldRolloutParams() == nil)
        model.worldRolloutStart = "2023-01-31"
        #expect(model.worldRolloutParams() == nil)
        model.worldRolloutEnd = "2023-02-05"
        let base = try #require(model.worldRolloutParams())
        #expect(base["model"] == .string("/tmp/world_model.json.gz"))
        #expect(base["path"] == .string("/tmp/table.csv"))
        #expect(base["start"] == .string("2023-01-31"))
        #expect(base["end"] == .string("2023-02-05"))
        #expect(base["disturbance_scale"] == .double(1.0))
        #expect(base["ar_carryover"] == .bool(true))
        #expect(base["scenario"] == nil)
        #expect(base["met_shifts"] == nil)
        #expect(base["species_scale"] == nil)
        #expect(base["n_boot"] == nil)

        model.worldRolloutScenario = " /tmp/scenario.csv "
        model.worldRolloutShifts = "ws=*1.2, temp=+2"
        model.worldRolloutSpeciesScale = "NO2=0.8"
        model.worldRolloutScale = 0
        model.worldRolloutCarryover = false
        model.worldRolloutBoots = 40
        model.worldRolloutBlockHours = 12
        let tuned = try #require(model.worldRolloutParams())
        #expect(tuned["scenario"] == .string("/tmp/scenario.csv"))
        #expect(tuned["met_shifts"] == .string("ws=*1.2, temp=+2"))
        #expect(tuned["species_scale"] == .string("NO2=0.8"))
        #expect(tuned["disturbance_scale"] == .double(0))
        #expect(tuned["ar_carryover"] == .bool(false))
        #expect(tuned["n_boot"] == .int(40))
        #expect(tuned["block_hours"] == .int(12))

        // A whitespace-only window is not a call.
        model.worldRolloutStart = "   "
        #expect(model.worldRolloutParams() == nil)
    }

    @Test func the_analysis_dials_reach_their_handlers() throws {
        let model = model()

        // Trend: the seed rides both the straight and segmented fits; zero
        // leaves it out so the engine's own seed is unchanged.
        #expect(model.trendParams() == nil)
        let raw = try JSONDecoder().decode(
            JSONValue.self,
            from: Data(#"{"path":"/tmp/r.csv","x":["a","b"],"columns":{"normalised":[1,2]}}"#.utf8)
        )
        model.series = try #require(SeriesPayload(raw))
        model.seriesColumn = "normalised"
        model.trendSeed = 42
        #expect(model.trendParams()?["seed"] == .int(42))
        model.trendSeed = 0
        #expect(model.trendParams()?["seed"] == nil)
        model.trendSegments = 2
        #expect(model.trendBreakParams("/tmp/r.csv")["seed"] == nil)
        model.trendSeed = 7
        #expect(model.trendBreakParams("/tmp/r.csv")["seed"] == .int(7))

        // Polar: nil without a table; the statistic is always named.
        model.tablePath = nil
        #expect(model.polarParams() == nil)
        model.tablePath = "/data/table.csv"
        #expect(model.polarParams()?["statistic"] == .string("mean"))
        model.polarStatistic = "p95"
        #expect(model.polarParams()?["statistic"] == .string("p95"))

        // Network: the Model page's meteorology is required; the pooled
        // table's own schema is sent only when named.
        #expect(model.networkParams() == nil)
        model.networkPanelPath = "/tmp/panel.csv"
        model.covariates = []
        #expect(model.networkParams() == nil)
        model.covariates = ["ws"]
        let network = try #require(model.networkParams())
        #expect(network["met_cols"] == .array([.string("ws")]))
        #expect(
            network["date_col"] == nil && network["unit_col"] == nil
                && network["value_col"] == nil)
        model.networkDateCol = "day"
        model.networkUnitCol = "site"
        model.networkValueCol = "pm"
        let mapped = try #require(model.networkParams())
        #expect(mapped["date_col"] == .string("day"))
        #expect(mapped["unit_col"] == .string("site"))
        #expect(mapped["value_col"] == .string("pm"))

        // Uncertainty: the archive plus the optional dials; invalid JSON is
        // left out rather than failing the run on a typo.
        #expect(model.uncertaintyParams() == nil)
        model.runArchive = "/runs/run"
        let plain = try #require(model.uncertaintyParams())
        #expect(
            plain["variables_resample"] == nil && plain["seed"] == nil
                && plain["n_cores"] == nil && plain["model_config"] == nil)
        model.uncertaintyResample = "ws, temp"
        model.uncertaintySeed = 11
        model.uncertaintyCores = 4
        model.uncertaintyModelConfig = #"{"n_trials": 6}"#
        let dialled = try #require(model.uncertaintyParams())
        #expect(dialled["variables_resample"] == .array([.string("ws"), .string("temp")]))
        #expect(dialled["seed"] == .int(11) && dialled["n_cores"] == .int(4))
        #expect(dialled["model_config"]?["n_trials"] == .int(6))
        model.uncertaintyModelConfig = "not json"
        #expect(model.uncertaintyParams()?["model_config"] == nil)
    }

    @Test func the_polar_and_wind_pages_find_the_wind_under_its_names() throws {
        let model = model()
        model.polarValue = "NO2"

        // Only the components: their pair is selected, and the bridge makes
        // ws/wd from them.
        model.table = try numericTable(["date", "NO2", "u10", "v10"])
        model.polarWindSpeed = "ws"
        model.polarWindDirection = "wd"
        model.ensurePolarColumns()
        #expect(model.polarWindSpeed == "u10" && model.polarWindDirection == "v10")
        #expect(model.polarValue == "NO2")
        #expect(model.tableHasWind)

        // A recognised pair is used under any case, over the components.
        model.table = try numericTable(["value", "WIND_SPEED", "Wind_Direction", "u10", "v10"])
        model.polarWindSpeed = "ws"
        model.polarWindDirection = "wd"
        model.ensurePolarColumns()
        #expect(model.polarWindSpeed == "WIND_SPEED")
        #expect(model.polarWindDirection == "Wind_Direction")

        // A pair already on the table is a deliberate choice: kept on a revisit.
        model.polarWindSpeed = "value"
        model.polarWindDirection = "u10"
        model.ensurePolarColumns()
        #expect(model.polarWindSpeed == "value" && model.polarWindDirection == "u10")

        // No wind at all: the pickers fall back (the page's hint says why),
        // and the value stays on a column the table has.
        model.table = try numericTable(["value", "so2"])
        model.polarWindSpeed = "ws"
        model.polarWindDirection = "wd"
        model.polarValue = "gone"
        model.ensurePolarColumns()
        #expect(!model.tableHasWind)
        #expect(model.polarWindSpeed == "value" && model.polarWindDirection == "value")
        #expect(model.polarValue == "value")
    }

    @Test func the_wind_view_payload_reads_both_roses_and_the_polar_grid() throws {
        let payload = WindViewPayload(
            try json(
                #"{"has_wind":true,"ws_col":"ws","wd_col":"wd","derived":false,"value_col":"NO2","speed":{"sectors":8,"edges":[0,2,4],"share":[[10,5,0],[0,1,2]]},"pollution":{"sectors":8,"edges":[0,10],"share":[[3,4]]},"polar":{"sectors":36,"speed_bins":8,"speed_edges":[0,1],"cells":[],"statistic":"mean"}}"#
            ))
        #expect(payload.hasWind && !payload.derived)
        #expect(payload.wsCol == "ws" && payload.valueCol == "NO2")
        #expect(payload.speed?.edges == [0, 2, 4] && payload.speed?.share.count == 2)
        #expect(payload.pollution?.share == [[3, 4]])
        #expect(payload.polar?.sectors == 36)

        // No wind: the page's message, without roses.
        let empty = WindViewPayload(try json(#"{"has_wind":false,"derived":false}"#))
        #expect(!empty.hasWind && empty.speed == nil && empty.polar == nil)

        // Made from u10/v10: the card says so.
        let made = WindViewPayload(try json(#"{"has_wind":true,"derived":true}"#))
        #expect(made.derived)
    }

    @Test func the_checkpoint_save_and_the_long_term_pseudo_column() throws {
        let model = model()

        // Save checkpoint: nothing to write until a folder is chosen. The
        // named checkpoint folder is re-saved; the built-in one carries the
        // page's covariates so its sidecar matches what runs would use.
        #expect(model.saveEstimatorParams() == nil)
        model.saveEstimatorOutput = "/tmp/saved"
        let builtin = try #require(model.saveEstimatorParams())
        #expect(builtin["out"] == .string("/tmp/saved"))
        #expect(builtin["path"] == nil)
        #expect(builtin["covariates"] == .array(model.covariateList.map { .string($0) }))
        model.chronosModelPath = "/models/adapter"
        let folder = try #require(model.saveEstimatorParams())
        #expect(folder["path"] == .string("/models/adapter"))
        #expect(folder["covariates"] == nil)
        model.chronosDevice = "cpu"
        #expect(model.saveEstimatorParams()?["device"] == .string("cpu"))

        // The long-term pseudo-column (date_unix + emi_base) is offered only
        // when the open table is an emission decomposition, and stays valid
        // through the picker's ensure step.
        #expect(model.hasLongTermSeries == false)
        let longRaw = try JSONDecoder().decode(
            JSONValue.self,
            from: Data(
                #"{"path":"/tmp/d.csv","x":["a"],"columns":{"date_unix":[1],"emi_base":[2]}}"#
                    .utf8))
        model.series = try #require(SeriesPayload(longRaw))
        #expect(model.hasLongTermSeries)
        model.seriesColumn = "long-term"
        model.ensureSeriesColumn()
        #expect(model.seriesColumn == "long-term")

        let plainRaw = try JSONDecoder().decode(
            JSONValue.self,
            from: Data(#"{"path":"/tmp/r.csv","x":["a"],"columns":{"normalised":[1]}}"#.utf8))
        model.series = try #require(SeriesPayload(plainRaw))
        #expect(model.hasLongTermSeries == false)
        model.ensureSeriesColumn()
        #expect(model.seriesColumn == "normalised")
    }

    @Test func the_rolling_page_hands_its_windows_and_cores_to_the_engine() throws {
        let model = model()
        #expect(model.rollingParams() == nil)

        model.runArchive = "/runs/run"
        let plain = try #require(model.rollingParams())
        #expect(plain["run"] == .string("/runs/run"))
        #expect(plain["window_days"] == .int(14) && plain["step_days"] == .int(7))
        #expect(plain["n_samples"] == .int(100))
        // 0 leaves the engine's own core choice.
        #expect(plain["n_cores"] == nil)

        model.rollingCores = 6
        let parallel = try #require(model.rollingParams())
        #expect(parallel["n_cores"] == .int(6))
    }

    @Test func the_pdp_page_switches_between_partial_dependence_and_ale() throws {
        let model = model()
        #expect(model.pdpParams() == nil)

        model.runArchive = "/runs/run"
        model.covariates = ["ws", "temp"]
        let pdp = try #require(model.pdpParams())
        #expect(pdp["kind"] == .string("pdp"))
        #expect(pdp["grid_points"] == .int(50) && pdp["bins"] == nil)
        #expect(pdp["vars"] == .array([.string("temp"), .string("ws")]))

        model.pdpKind = "ale"
        model.pdpBins = 30
        let ale = try #require(model.pdpParams())
        #expect(ale["kind"] == .string("ale"))
        #expect(ale["bins"] == .int(30) && ale["grid_points"] == nil)
    }

    @Test func event_detection_keeps_its_own_chronos_window() throws {
        let model = model()
        #expect(model.eventsRequest() == nil)
        model.normalisedPath = "/runs/normalised.csv"
        model.eventsMethod = "iqr"
        var command = try #require(model.eventsRequest())
        #expect(command.prefix(2) == ["events", "/runs/normalised.csv"])
        #expect(command.contains("--k") && !command.contains("--adaptive"))

        model.eventsMethod = "chronos"
        model.chronosContextLength = 2048
        model.eventsAdaptive = true
        command = try #require(model.eventsRequest())
        #expect(command.contains("--adaptive"))
        // Its own window is zero, so the Chronos card's is used.
        let context = try #require(command.firstIndex(of: "--context-length"))
        #expect(command[context + 1] == "2048")
        #expect(!command.contains("--prediction-length"))

        model.eventsContextLength = 512
        model.eventsPredictionLength = 24
        command = try #require(model.eventsRequest())
        #expect(command[context + 1] == "512")
        let prediction = try #require(command.firstIndex(of: "--prediction-length"))
        #expect(command[prediction + 1] == "24")

        // JEPA reads the working table against the ticked meteorology: its
        // command exists only once a table, a target and covariates are set.
        model.eventsMethod = "jepa"
        model.normalisedPath = nil
        model.tablePath = nil
        #expect(model.eventsRequest() == nil)
        model.tablePath = "/data/table.csv"
        model.target = ""
        #expect(model.eventsRequest() == nil)
        model.target = "pm25"
        model.covariates = []
        #expect(model.eventsRequest() == nil)
        model.covariates = ["ws", "temp"]
        command = try #require(model.eventsRequest())
        #expect(command.prefix(2) == ["events", "/data/table.csv"])
        #expect(command.contains("--value-col") && command.contains("pm25"))
        let covariates = try #require(command.firstIndex(of: "--covariates"))
        #expect(command[covariates + 1] == "temp,ws")
        #expect(!command.contains("--direction"))
        #expect(command.contains("--seed"))
    }

    @Test func the_pages_result_file_is_what_export_copies() throws {
        let model = model()
        model.normalisedPath = "/runs/normalised.csv"
        model.panel = .normalise
        #expect(model.currentResultPath == "/runs/normalised.csv")
        model.decompositionPath = "/runs/decomposition.csv"
        model.panel = .decompose
        #expect(model.currentResultPath == "/runs/decomposition.csv")
        model.panel = .trend
        #expect(model.currentResultPath == nil)
        model.screenPath = "/runs/screen/cleaned.csv"
        model.panel = .data
        #expect(model.currentResultPath == "/runs/screen/cleaned.csv")
        model.panel = .benchmark
        model.benchmarkScoresPath = "/runs/benchmark/scores.json"
        #expect(model.currentResultPath == "/runs/benchmark/scores.json")

        // A copy keeps the bytes and replaces an existing destination.
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-export-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let source = folder.appendingPathComponent("source.csv").path
        let destination = folder.appendingPathComponent("copy.csv").path
        try Data("a,b\n1,2\n".utf8).write(to: URL(fileURLWithPath: source))
        try Data("old".utf8).write(to: URL(fileURLWithPath: destination))
        try model.copyFile(from: source, to: destination)
        #expect(try String(contentsOfFile: destination, encoding: .utf8) == "a,b\n1,2\n")
        #expect(model.status == destination)
    }

    private func json(_ text: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    /// A table whose columns are all numeric, as the chemistry selectors read them.
    private func numericTable(_ names: [String]) throws -> TableSummary {
        let listed = names.map { "\"\($0)\"" }.joined(separator: ",")
        let fields = names
            .map { #"{"name":"\#($0)","numeric":true,"role":"met"}"# }
            .joined(separator: ",")
        return try #require(
            TableSummary(
                try json(
                    #"{"source":"t","rows":96,"columns":[\#(listed)],"fields":[\#(fields)]}"#)))
    }

    private func table(columns: [String]) throws -> TableSummary {
        let names = columns.map { "\"\($0)\"" }.joined(separator: ",")
        return try #require(
            TableSummary(try json(#"{"source":"pool","rows":48,"columns":[\#(names)]}"#)))
    }

    @Test func the_station_download_reads_the_network_and_the_written_list() throws {
        let model = model()
        // No pollutants -> nothing to search for.
        model.stationPollutants = ""
        #expect(model.stationListParams() == nil)
        model.stationPollutants = "PM2.5, NO2 , O3"
        let list = try #require(model.stationListParams())
        #expect(list["provider"] == .string("uk"))
        #expect(list["source"] == .string("aurn"))
        #expect(
            list["pollutants"] == .array([.string("PM2.5"), .string("NO2"), .string("O3")]))
        // A non-UK provider takes the country, not the openair source.
        model.stationProvider = "eea"
        model.stationCountry = "DE"
        let eea = try #require(model.stationListParams())
        #expect(eea["source"] == nil && eea["country"] == .string("DE"))

        // The fetch needs the written station list and at least one code.
        #expect(model.stationFetchParams() == nil)
        model.stationListPath = "/runs/stations/stations-abcd1234.csv"
        model.stationCodes = " DE0001, DE0002 "
        model.stationFrom = "2020-01-01"
        model.stationTo = "2020-12-31"
        let fetch = try #require(model.stationFetchParams())
        #expect(fetch["stations_path"] == .string("/runs/stations/stations-abcd1234.csv"))
        #expect(fetch["codes"] == .string("DE0001,DE0002"))
        #expect(fetch["date_from"] == .string("2020-01-01"))
        #expect(fetch["date_to"] == .string("2020-12-31"))
        #expect(fetch["met"] == .string("openmeteo"))
        model.stationMet = "cds"
        #expect(model.stationFetchParams()?["met"] == .string("cds"))

        // Blank dates fall back to Qt's default range: three years to
        // three days before today, as ISO dates.
        model.stationFrom = ""
        model.stationTo = ""
        let (from, to) = model.stationDateRange()
        #expect(from.count == 10 && to.count == 10 && from < to)
    }

    @Test func the_site_embedding_reads_the_network_table_and_names_its_dials() throws {
        let model = model()
        // The pooled table is the network page's; without it there is
        // nothing to embed, and an inverted group range is not a run.
        #expect(model.embedSitesParams() == nil)
        model.networkPanelPath = "/tmp/panel.csv"
        model.networkDateCol = "day"
        model.networkUnitCol = "site"
        model.networkValueCol = "pm"
        let base = try #require(model.embedSitesParams())
        #expect(base["path"] == .string("/tmp/panel.csv"))
        #expect(base["date_col"] == .string("day"))
        #expect(base["site_col"] == .string("site"))
        #expect(base["value_col"] == .string("pm"))
        #expect(base["k_range"] == .string("2,11"))
        #expect(base["metric"] == .string("euclidean"))
        #expect(base["projection"] == .string("pca"))
        #expect(base["seed"] == .int(0))
        // Auto context, no grouping column and the engine's own device are
        // left out rather than sent as empty strings.
        #expect(base["context_length"] == nil && base["group_col"] == nil)
        #expect(base["device"] == nil)

        model.embedContextLength = 512
        model.embedGroupCol = "kind"
        model.embedKMin = 2
        model.embedKMax = 6
        model.embedMetric = "cosine"
        model.embedProjection = "umap"
        model.embedSeed = 3
        model.chronosDevice = "cpu"
        let tuned = try #require(model.embedSitesParams())
        #expect(tuned["context_length"] == .int(512))
        #expect(tuned["group_col"] == .string("kind"))
        #expect(tuned["k_range"] == .string("2,6"))
        #expect(tuned["metric"] == .string("cosine"))
        #expect(tuned["projection"] == .string("umap"))
        #expect(tuned["seed"] == .int(3))
        #expect(tuned["device"] == .string("cpu"))

        model.embedKMin = 8
        model.embedKMax = 4
        #expect(model.embedSitesParams() == nil)

        // The vectors CSV is a printable result once one exists: the print
        // figure re-draws it, reading its settings from the summary beside it.
        model.embedVectorsPath = "/runs/embedding/embedding_vectors.csv"
        model.figureKind = "embedding"
        #expect(model.availableFigureKinds.contains("embedding"))
        let request = try #require(model.figureRequest())
        #expect(request[0] == "figure")
        #expect(request[1] == "/runs/embedding/embedding_vectors.csv")
        #expect(request.contains("embedding"))
    }

    @Test func the_attention_result_is_a_printable_figure_with_its_lag_and_summary() throws {
        let model = model()
        model.attentionPath = "/runs/attention/attention_groups.csv"
        model.attentionTimePath = "/runs/attention/attention_time.csv"
        model.attentionSummaryPath = "/runs/attention/attention_summary.json"
        #expect(model.availableFigureKinds.contains("attention"))
        model.figureKind = "attention"
        #expect(model.effectiveFigureKind == "attention")
        #expect(model.canFigure)

        let request = try #require(model.figureRequest())
        #expect(request[0] == "figure")
        #expect(request[1] == "/runs/attention/attention_groups.csv")
        let kind = try #require(request.firstIndex(of: "--kind"))
        #expect(request[kind + 1] == "attention")
        let time = try #require(request.firstIndex(of: "--time"))
        #expect(request[time + 1] == "/runs/attention/attention_time.csv")
        let summary = try #require(request.firstIndex(of: "--summary"))
        #expect(request[summary + 1] == "/runs/attention/attention_summary.json")

        // The lag profile and summary are optional files beside the input;
        // the variable panel alone still lays out.
        model.attentionTimePath = nil
        model.attentionSummaryPath = nil
        let bare = try #require(model.figureRequest())
        #expect(!bare.contains("--time") && !bare.contains("--summary"))
    }

    @Test func the_model_check_results_are_printable_figures() throws {
        let model = model()
        model.tablePath = nil
        #expect(model.availableFigureKinds.isEmpty)

        // The dependence grids, the fit and its bounds are what the PDP and
        // SCM pages hold; each result alone adds its kind, in page order.
        model.pdpPath = "/runs/pdp/pdp.csv"
        model.chronosPDPPath = "/runs/chronos/chronos_pdp.csv"
        model.scmPath = "/runs/scm/scm.csv"
        model.scmHonestPath = "/runs/scm/scm_honest_did.csv"
        #expect(
            model.availableFigureKinds
                == ["pdp", "chronos-pdp", "scm", "honest-did", "scm-event-study"])

        model.figureKind = "pdp"
        var request = try #require(model.figureRequest())
        #expect(request[0] == "figure")
        #expect(request[1] == "/runs/pdp/pdp.csv")
        var kind = try #require(request.firstIndex(of: "--kind"))
        #expect(request[kind + 1] == "pdp")

        model.figureKind = "chronos-pdp"
        request = try #require(model.figureRequest())
        #expect(request[1] == "/runs/chronos/chronos_pdp.csv")
        kind = try #require(request.firstIndex(of: "--kind"))
        #expect(request[kind + 1] == "chronos-pdp")

        // The dashboard draws a cutoff line, so the fit's cutoff is needed;
        // the card stays disabled until it is known.
        model.figureKind = "scm"
        #expect(!model.canFigure)
        #expect(model.figureRequest() == nil)
        model.cutoff = " 2023-04-01 "
        request = try #require(model.figureRequest())
        #expect(request[1] == "/runs/scm/scm.csv")
        let cutoff = try #require(request.firstIndex(of: "--cutoff"))
        #expect(request[cutoff + 1] == "2023-04-01")

        // The bounds figure names the class and level the table was fitted
        // with; drafts edited since the run must not relabel it.
        model.figureKind = "honest-did"
        model.scmHonestMethod = "smoothness"
        model.scmHonestCI = 0.9
        model.scmHonestMethodDone = "relative_magnitude"
        model.scmHonestCIDone = 0.95
        model.scmHonestBreakdownM = 1.5
        request = try #require(model.figureRequest())
        #expect(request[1] == "/runs/scm/scm_honest_did.csv")
        let method = try #require(request.firstIndex(of: "--method"))
        #expect(request[method + 1] == "relative_magnitude")
        let level = try #require(request.firstIndex(of: "--ci-level"))
        #expect(request[level + 1] == "0.95")
        let breakdown = try #require(request.firstIndex(of: "--breakdown-m"))
        #expect(request[breakdown + 1] == "1.5")

        // A result restored from an older session has no recorded class
        // and level, so the dials speak; an infinite M* is not marked.
        model.scmHonestMethodDone = ""
        model.scmHonestCIDone = nil
        model.scmHonestBreakdownM = nil
        request = try #require(model.figureRequest())
        let levelIndex = try #require(request.firstIndex(of: "--ci-level"))
        #expect(request[levelIndex + 1] == "0.9")
        let methodIndex = try #require(request.firstIndex(of: "--method"))
        #expect(request[methodIndex + 1] == "smoothness")
        #expect(!request.contains("--breakdown-m"))
    }

    @Test func the_report_can_embed_the_print_figure_when_the_browser_can_show_it() throws {
        let model = model()
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-figure-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let png = folder.appendingPathComponent("figure.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: png)

        model.reportRun = "/runs/run.joblib"
        model.reportEmbedFigure = true
        model.figurePath = png.path
        #expect(model.canEmbedFigure)
        var request = try #require(model.reportRequest())
        let flag = try #require(request.firstIndex(of: "--extra-image"))
        #expect(request[flag + 1] == png.path)

        // A PDF is a file a page cannot inline; the switch is offered off
        // and the request leaves it out.
        let pdf = folder.appendingPathComponent("figure.pdf")
        try Data([0x25, 0x50, 0x44, 0x46]).write(to: pdf)
        model.figurePath = pdf.path
        #expect(!model.canEmbedFigure)
        request = try #require(model.reportRequest())
        #expect(!request.contains("--extra-image"))

        // Markdown carries no image bytes, so an HTML-only option.
        model.figurePath = png.path
        model.reportFormat = "md"
        #expect(!model.canEmbedFigure)
        request = try #require(model.reportRequest())
        #expect(!request.contains("--extra-image"))

        // The switch is opt-in: an existing attainable figure is not
        // attached unless asked for.
        model.reportFormat = "html"
        model.reportEmbedFigure = false
        request = try #require(model.reportRequest())
        #expect(!request.contains("--extra-image"))
    }

    @Test func the_transport_maps_are_printable_from_their_companion_files() throws {
        let model = model()
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-transport-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let grid = folder.appendingPathComponent("receptor_grid_wcwt.csv")
        let gridSummary = folder.appendingPathComponent("receptor_grid_wcwt.json")
        try "lat,lon,value,weighted,weight,exposure,count\n".write(
            to: grid, atomically: true, encoding: .utf8)
        try "{}".write(to: gridSummary, atomically: true, encoding: .utf8)
        let regions = folder.appendingPathComponent("source_inversion_regions.csv")
        let contributions = folder.appendingPathComponent(
            "source_inversion_contributions.csv")
        try "region,mean_contribution\nnorth,1\n".write(
            to: regions, atomically: true, encoding: .utf8)
        try "date,observed,predicted\n".write(
            to: contributions, atomically: true, encoding: .utf8)

        model.receptorGridPath = grid.path
        model.sourceInversionPath = regions.path
        #expect(
            model.availableFigureKinds
                == ["receptor-grid", "footprints", "polar", "roses", "series"])

        model.figureKind = "receptor-grid"
        #expect(model.canFigure)
        var request = try #require(model.figureRequest())
        #expect(request[1] == grid.path)
        var kind = try #require(request.firstIndex(of: "--kind"))
        #expect(request[kind + 1] == "receptor-grid")

        // The transport card's region outlines ride along, as the Qt
        // window's receptor map draws them. Only files still on disk are
        // passed: the CLI validates every --region-file it is given.
        let outline = folder.appendingPathComponent("regions.geojson")
        try "{}".write(to: outline, atomically: true, encoding: .utf8)
        model.trajRegionFile = outline.path
        model.trajRegionFiles =
            "gone=\(folder.appendingPathComponent("gone.geojson").path)"
        request = try #require(model.figureRequest())
        let regionFlags = request.indices.filter { request[$0] == "--region-file" }
        #expect(regionFlags.count == 1)
        if let flag = regionFlags.first { #expect(request[flag + 1] == outline.path) }

        model.figureKind = "footprints"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(request[1] == regions.path)
        kind = try #require(request.firstIndex(of: "--kind"))
        #expect(request[kind + 1] == "footprints")

        // The figure is drawn from files the step wrote beside the result;
        // without them it cannot say which receptor or grid it shows, so
        // the card is offered disabled rather than failing after a run.
        try FileManager.default.removeItem(at: gridSummary)
        model.figureKind = "receptor-grid"
        #expect(!model.canFigure)
        try FileManager.default.removeItem(at: contributions)
        model.figureKind = "footprints"
        #expect(!model.canFigure)
    }

    @Test func the_world_model_results_are_printable_figures() throws {
        let model = model()
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-world-figure-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let rollout = folder.appendingPathComponent("world_rollout.csv")
        let summary = folder.appendingPathComponent("world_rollout_summary.json")
        try "date,NO2_actual,NO2_counterfactual,NO2_difference\n".write(
            to: rollout, atomically: true, encoding: .utf8)
        try "{}".write(to: summary, atomically: true, encoding: .utf8)
        let archive = folder.appendingPathComponent("world_model.json.gz")
        try "{}".write(to: archive, atomically: true, encoding: .utf8)
        let interactions = folder.appendingPathComponent("interactions.csv")
        try "term,kind\n".write(to: interactions, atomically: true, encoding: .utf8)
        let std = folder.appendingPathComponent("interactions_std_matrix.csv")
        let mean = folder.appendingPathComponent("interactions_mean_matrix.csv")
        try "feature,t2m\n".write(to: std, atomically: true, encoding: .utf8)
        try "feature,t2m\n".write(to: mean, atomically: true, encoding: .utf8)

        model.worldRolloutPath = rollout.path
        model.worldRolloutSummaryPath = summary.path
        model.worldModelPath = archive.path
        model.decompositionInteractionsPath = interactions.path
        #expect(
            model.availableFigureKinds
                == [
                    "world-rollout", "separability-landscape", "shapley", "polar", "roses",
                    "series",
                ])

        model.figureKind = "world-rollout"
        #expect(model.canFigure)
        var request = try #require(model.figureRequest())
        #expect(request[1] == rollout.path)
        var kind = try #require(request.firstIndex(of: "--kind"))
        #expect(request[kind + 1] == "world-rollout")
        var flag = try #require(request.firstIndex(of: "--summary"))
        #expect(request[flag + 1] == summary.path)

        model.figureKind = "separability-landscape"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(request[1] == model.tablePath)
        flag = try #require(request.firstIndex(of: "--model"))
        #expect(request[flag + 1] == archive.path)

        model.figureKind = "shapley"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(request[1] == interactions.path)
        #expect(!request.contains("--stat"))
        model.figureShapleyMean = true
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--stat"))
        #expect(request[flag + 1] == "mean")

        // The summary alone has no heatmap to draw; both matrices are the
        // gate, and the summary's absence only removes the rollout badge.
        try FileManager.default.removeItem(at: mean)
        #expect(!model.canFigure)
        try FileManager.default.removeItem(at: summary)
        model.figureKind = "world-rollout"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(!request.contains("--summary"))
        model.worldModelPath = nil
        #expect(!model.availableFigureKinds.contains("separability-landscape"))
    }

    @Test func the_causal_diagnostics_are_printable_figures() throws {
        let model = model()
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-causal-figure-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let effect = folder.appendingPathComponent("scm_effect.csv")
        try "date,effect\n".write(to: effect, atomically: true, encoding: .utf8)
        let placebo = folder.appendingPathComponent("scm_placebo_space.csv")
        try "date,effect,lower,upper\n".write(to: placebo, atomically: true, encoding: .utf8)
        let uncertainty = folder.appendingPathComponent("scm_uncertainty_bootstrap.csv")
        try "date,effect,low,high\n".write(to: uncertainty, atomically: true, encoding: .utf8)
        let scores = folder.appendingPathComponent("events_scores.csv")
        try "date,score,threshold\n".write(to: scores, atomically: true, encoding: .utf8)
        let episodes = folder.appendingPathComponent("events.csv")
        try "start,end,n\n".write(to: episodes, atomically: true, encoding: .utf8)

        model.scmPath = effect.path
        model.scmPlaceboPath = placebo.path
        model.scmUncertaintyPath = uncertainty.path
        model.eventsPath = episodes.path
        model.eventScorePath = scores.path
        #expect(
            model.availableFigureKinds
                == [
                    "scm", "scm-event-study", "scm-placebo", "scm-uncertainty",
                    "jepa-anomalies", "polar", "roses", "series",
                ])

        // The three causal figures mark the intervention: no cutoff, no
        // figure — the same gate the synthetic-control kind has.
        model.figureKind = "scm-event-study"
        #expect(!model.canFigure)
        model.cutoff = "2023-01-15"
        #expect(model.canFigure)
        var request = try #require(model.figureRequest())
        #expect(request[1] == effect.path)
        var flag = try #require(request.firstIndex(of: "--cutoff"))
        #expect(request[flag + 1] == "2023-01-15")
        flag = try #require(request.firstIndex(of: "--band"))
        #expect(request[flag + 1] == placebo.path)

        model.figureKind = "scm-placebo"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(request[1] == placebo.path)
        #expect(request.contains("--cutoff"))

        model.figureKind = "scm-uncertainty"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(request[1] == uncertainty.path)

        // The strip is scored on the record on screen, against the target
        // the events run used; its score file and episodes are the gate.
        model.figureKind = "jepa-anomalies"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(request[1] == model.tablePath)
        flag = try #require(request.firstIndex(of: "--score"))
        #expect(request[flag + 1] == scores.path)
        flag = try #require(request.firstIndex(of: "--events"))
        #expect(request[flag + 1] == episodes.path)
        flag = try #require(request.firstIndex(of: "--value-col"))
        #expect(request[flag + 1] == "NO2")

        // A classical strip records the series and column the bridge
        // scored; the figure follows that record, not the working table.
        let normalised = folder.appendingPathComponent("normalised.csv")
        try "date,PM2.5\n".write(to: normalised, atomically: true, encoding: .utf8)
        try #"{"source": "\#(normalised.path)", "column": "PM2.5", "method": "iqr"}"#
            .write(
                to: URL(fileURLWithPath: scores.path + ".json"), atomically: true,
                encoding: .utf8)
        request = try #require(model.figureRequest())
        #expect(request[1] == normalised.path)
        flag = try #require(request.firstIndex(of: "--value-col"))
        #expect(request[flag + 1] == "PM2.5")

        try FileManager.default.removeItem(at: scores)
        #expect(!model.canFigure)
        try FileManager.default.removeItem(at: placebo)
        model.figureKind = "scm-event-study"
        #expect(model.canFigure)
        request = try #require(model.figureRequest())
        #expect(!request.contains("--band"))
    }

    @Test func the_table_views_are_printable_figures() throws {
        let model = model()
        model.polarValue = "pm25"
        model.polarWindDirection = "wd"
        model.polarWindSpeed = "ws"
        model.polarStatistic = "p95"
        #expect(model.availableFigureKinds == ["polar", "roses", "series"])

        model.figureKind = "polar"
        #expect(model.canFigure)
        var request = try #require(model.figureRequest())
        #expect(request[1] == model.tablePath)
        var flag = try #require(request.firstIndex(of: "--value-col"))
        #expect(request[flag + 1] == "pm25")
        flag = try #require(request.firstIndex(of: "--wd-col"))
        #expect(request[flag + 1] == "wd")
        flag = try #require(request.firstIndex(of: "--ws-col"))
        #expect(request[flag + 1] == "ws")
        flag = try #require(request.firstIndex(of: "--statistic"))
        #expect(request[flag + 1] == "p95")

        model.figureKind = "roses"
        request = try #require(model.figureRequest())
        #expect(request.contains("--wd-col") && request.contains("--ws-col"))
        #expect(!request.contains("--statistic"))

        // The cycle profiles exist once the Data page charts a column; the
        // figure follows that column.
        model.cycleColumn = "pm25"
        #expect(model.availableFigureKinds == ["polar", "roses", "cycles", "series"])
        model.figureKind = "cycles"
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--value-col"))
        #expect(request[flag + 1] == "pm25")

        // The generic series redraws the page's target column at print size.
        model.figureKind = "series"
        request = try #require(model.figureRequest())
        #expect(request[1] == model.tablePath)
        flag = try #require(request.firstIndex(of: "--value-col"))
        #expect(request[flag + 1] == "NO2")

        // The Qt print view's panel lettering: off by default, and the
        // CLI's --panel-letters goes before the run when asked for.
        #expect(!request.contains("--panel-letters"))
        model.figurePanelLetters = true
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--panel-letters"))
        #expect(request[flag + 1] == "a")
        // The dialog's style, weight and starting letter.
        #expect(!request.contains("--panel-start") && !request.contains("--panel-plain"))
        model.figurePanelStyle = "(A)"
        model.figurePanelBold = false
        model.figurePanelStart = "c"
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--panel-letters"))
        #expect(request[flag + 1] == "(A)")
        flag = try #require(request.firstIndex(of: "--panel-start"))
        #expect(request[flag + 1] == "c")
        #expect(request.contains("--panel-plain"))

        // The dialog's height and formula switches: quiet at their defaults
        // (the figure's own height, chemistry's lettering).
        #expect(!request.contains("--height-mm") && !request.contains("--no-formulas"))
        model.figureHeight = 120
        model.figureFormulas = false
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--height-mm"))
        #expect(request[flag + 1] == "120.0")
        #expect(request.contains("--no-formulas"))

        // The dialog's legend, line and colour-bar adjustments stay quiet
        // until asked for.
        #expect(
            !request.contains("--legend-loc") && !request.contains("--line-width")
                && !request.contains("--colorbar-loc"))
        model.figureLegendLoc = "lower right"
        model.figureLegendColumns = 2
        model.figureLegendSize = 7
        model.figureLegendFrame = "off"
        model.figureLineWidth = 1.5
        model.figureMarkerSize = 3
        model.figureColorbarLoc = "bottom"
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--legend-loc"))
        #expect(request[flag + 1] == "lower right")
        flag = try #require(request.firstIndex(of: "--legend-columns"))
        #expect(request[flag + 1] == "2")
        flag = try #require(request.firstIndex(of: "--legend-size"))
        #expect(request[flag + 1] == "7.0")
        #expect(request.contains("--no-legend-frame"))
        flag = try #require(request.firstIndex(of: "--line-width"))
        #expect(request[flag + 1] == "1.5")
        flag = try #require(request.firstIndex(of: "--marker-size"))
        #expect(request[flag + 1] == "3.0")
        flag = try #require(request.firstIndex(of: "--colorbar-loc"))
        #expect(request[flag + 1] == "bottom")

        // The tick labels and the colour bar's pinned size. A rotation of 0
        // is a choice (flat labels), so only a non-number is "keep".
        #expect(!request.contains("--tick-size") && !request.contains("--colorbar-width-mm"))
        model.figureTickSize = 7
        model.figureTickRotation = "30"
        model.figureColorbarWidth = 40
        model.figureColorbarHeight = 5
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--tick-size"))
        #expect(request[flag + 1] == "7.0")
        flag = try #require(request.firstIndex(of: "--tick-rotation"))
        #expect(request[flag + 1] == "30")
        flag = try #require(request.firstIndex(of: "--colorbar-width-mm"))
        #expect(request[flag + 1] == "40.0")
        flag = try #require(request.firstIndex(of: "--colorbar-height-mm"))
        #expect(request[flag + 1] == "5.0")
        model.figureTickRotation = "0"
        request = try #require(model.figureRequest())
        flag = try #require(request.firstIndex(of: "--tick-rotation"))
        #expect(request[flag + 1] == "0")
        model.figureTickRotation = "flat"
        request = try #require(model.figureRequest())
        #expect(!request.contains("--tick-rotation"))
    }

    @Test func causal_physics_engines_and_audits_build_exact_requests() throws {
        let model = model()
        model.sourcePath = "/tmp/source.csv"
        model.tablePath = "/tmp/source.csv"
        model.table = TableSummary(
            try json(
                """
                {
                  "source": "/tmp/source.csv",
                  "rows": 500,
                  "columns": ["date", "no2", "co", "ws", "blh", "blh_sonde", "t2m"],
                  "span": ["2023-01-01", "2023-02-01"],
                  "step": ["hourly", "逐小时"],
                  "fields": [
                    {"name": "no2", "numeric": true, "role": "pollutant", "missing": 0},
                    {"name": "co", "numeric": true, "role": "pollutant", "missing": 0},
                    {"name": "ws", "numeric": true, "role": "met", "missing": 0},
                    {"name": "blh", "numeric": true, "role": "met", "missing": 0},
                    {"name": "blh_sonde", "numeric": true, "role": "met", "missing": 400},
                    {"name": "t2m", "numeric": true, "role": "met", "missing": 0}
                  ],
                  "preview": []
                }
                """))
        model.target = "no2"
        model.covariates = ["ws", "blh", "t2m"]
        model.pathThermalVars = ["t2m"]
        model.pathConditionalK = 40
        model.pathDecoupleDirectThermal = true
        model.pathHeatingBase = "16"
        model.tracerColumn = "co"
        model.simexNoisyVar = "blh"
        model.simexNoiseSD = 0.35
        model.simexExtrap = "rational"
        model.simexErrorAutocorr = 0.70
        model.worldModelBackground = "auto"

        // 1. Path-conditional P(M_disp | M_dual) with Estimand C decoupling
        model.normaliseEngine = "path"
        let pathReq = try #require(model.normaliseRequest())
        #expect(pathReq.command.first == "normalise-path")
        #expect(pathReq.command.contains("--dispersion-vars"))
        #expect(pathReq.command.contains("--thermal-vars"))
        #expect(pathReq.command.contains("--conditional-k"))
        #expect(pathReq.command.contains("--decouple-direct-thermal"))
        #expect(pathReq.command.contains("--heating-base"))
        #expect(pathReq.command.contains("16"))

        // 2. Conservative tracer ratio
        model.normaliseEngine = "tracer"
        let tracerReq = try #require(model.normaliseRequest())
        #expect(tracerReq.command.first == "normalise-tracer")
        #expect(tracerReq.command.contains("--tracer"))

        // 3. Model-agnostic SIMEX EIV debiasing with AR(1) autocorrelation
        model.normaliseEngine = "simex"
        let simexReq = try #require(model.normaliseRequest())
        #expect(simexReq.command.first == "simex-deweather")
        #expect(simexReq.command.contains("--noise-sd"))
        #expect(simexReq.command.contains("rational"))
        #expect(simexReq.command.contains("--error-autocorr"))
        #expect(simexReq.command.contains("0.70"))

        // 3b. World model with explicit background subtraction
        let wmCmd = try #require(model.worldModelCommand())
        #expect(wmCmd.first == "world-model")
        #expect(wmCmd.contains("--background"))
        #expect(wmCmd.contains("auto"))

        // 4. Synchronous bridge diagnostics & stability feature flags
        let stab = try #require(model.metFeaturesParams(includeMemory: false, includeStability: true))
        #expect(stab["include_stability"] == .bool(true))

        let med = try #require(model.auditMediationParams())
        #expect(med["temp_col"] == .string("t2m"))

        model.normalisedPath = "/tmp/normalised.csv"
        let eiv = try #require(model.auditEIVParams())
        #expect(eiv["result"] == .string("/tmp/normalised.csv"))

        model.calMetColumn = "blh"
        model.calRefColumn = "blh_sonde"
        let cal = try #require(model.calibrateMetParams())
        #expect(cal["met_col"] == .string("blh"))
        #expect(cal["reference_col"] == .string("blh_sonde"))

        model.fuseBlhColumn = "blh"
        model.fuseWsColumn = "ws"
        model.fuseTempColumn = "t2m"
        model.fuseKalmanTau = 4.0
        let fuse = try #require(model.fuseBlhParams())
        #expect(fuse["blh_col"] == .string("blh"))
        #expect(fuse["ws_col"] == .string("ws"))
        #expect(fuse["temp_col"] == .string("t2m"))
        #expect(fuse["kalman_tau_hours"] == .double(4.0))
    }

    /// The `--model-config` the engine is handed.
    private func sent(_ model: AppModel) throws -> [String: JSONValue] {
        let options = model.fitSettings.options
        let flag = try #require(options.firstIndex(of: "--model-config"))
        return try json(options[flag + 1]).objectValue ?? [:]
    }
}

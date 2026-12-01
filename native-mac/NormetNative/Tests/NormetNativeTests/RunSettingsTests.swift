import Foundation
import Testing

@testable import NormetNative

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
                "normalise", "/tmp/model.joblib", "--resample-vars", "temp,ws",
                "--n-samples", "100", "--out", "normalised.csv", "--run-path", "run",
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

    private func json(_ text: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    private func table(columns: [String]) throws -> TableSummary {
        let names = columns.map { "\"\($0)\"" }.joined(separator: ",")
        return try #require(
            TableSummary(try json(#"{"source":"pool","rows":48,"columns":[\#(names)]}"#)))
    }

    /// The `--model-config` the engine is handed.
    private func sent(_ model: AppModel) throws -> [String: JSONValue] {
        let options = model.fitSettings.options
        let flag = try #require(options.firstIndex(of: "--model-config"))
        return try json(options[flag + 1]).objectValue ?? [:]
    }
}

import Foundation

/// LightGBM's search settings. The defaults are the engine's own, so a fit with
/// nothing changed is the fit the library makes.
struct LightGBMSettings: Sendable, Equatable, Codable {
    /// Hyperparameter sets tried by the random search.
    var trials = 50
    /// Folds each trial is scored on.
    var folds = 5
    /// The most boosting rounds a fit may use.
    var rounds = 1000
    /// Rounds without improvement before a fit stops; 0 never stops early.
    var earlyStopping = 20
    var learningRateMin = 0.01
    var learningRateMax = 0.3
    /// Bounds on the leaves per tree; nil lets the engine set them from the rows.
    var leavesMin: Int?
    var leavesMax: Int?
    /// "random" folds, or "blocked" ones that are contiguous in time.
    var folding = "random"

    var modelConfig: [String: JSONValue] {
        var config: [String: JSONValue] = [
            "n_trials": .int(trials), "cv_folds": .int(folds), "nrounds": .int(rounds),
            "early_stopping_rounds": .int(earlyStopping),
            "learning_rate_min": .double(learningRateMin),
            "learning_rate_max": .double(learningRateMax),
            "cv_strategy": .string(folding),
        ]
        if let leavesMin { config["num_leaves_min"] = .int(leavesMin) }
        if let leavesMax { config["num_leaves_max"] = .int(leavesMax) }
        return config
    }

    /// Why a fit cannot run with these settings, in English and Chinese.
    var problem: (String, String)? {
        if trials < 1 { return ("Search trials must be at least 1", "搜索次数至少为 1") }
        if folds < 2 { return ("CV folds must be at least 2", "交叉验证折数至少为 2") }
        if rounds < 1 { return ("Boosting rounds must be at least 1", "提升轮数至少为 1") }
        if earlyStopping < 0 {
            return ("Early stopping cannot be negative", "早停轮数不能为负")
        }
        if learningRateMin <= 0 || learningRateMax < learningRateMin {
            return (
                "The learning rate needs 0 < lowest ≤ highest",
                "学习率需满足 0 < 下限 ≤ 上限")
        }
        if let low = leavesMin, low < 2 {
            return ("A tree needs at least 2 leaves", "每棵树至少 2 个叶子")
        }
        if let high = leavesMax, high <= max(leavesMin ?? 1, 1) {
            return (
                "The most leaves must exceed the fewest", "叶子数上限必须大于下限")
        }
        return nil
    }
}

/// FLAML's AutoML search settings, with the engine's defaults.
struct FlamlSettings: Sendable, Equatable, Codable {
    /// The learners the search may try, in the order they are listed.
    static let learners = ["lgbm", "xgboost", "xgb_limitdepth", "rf", "extra_tree", "histgb"]

    /// Configurations the search may try: a count, not a clock, so a rerun finds
    /// the same model.
    var trials = 30
    var estimators: Set<String> = ["lgbm"]
    /// What the search optimises on its validation rows: "r2", "rmse" or "mae".
    var metric = "r2"
    /// "auto", "random", "blocked" or "time".
    var validation = "auto"

    var estimatorList: [String] { Self.learners.filter(estimators.contains) }

    var modelConfig: [String: JSONValue] {
        [
            "max_iter": .int(trials),
            "estimator_list": .array(estimatorList.map { .string($0) }),
            "metric": .string(metric),
            "cv_strategy": .string(validation),
        ]
    }

    var problem: (String, String)? {
        if trials < 1 { return ("Search trials must be at least 1", "搜索次数至少为 1") }
        if estimatorList.isEmpty { return ("Tick at least one learner", "请至少勾选一个学习器") }
        return nil
    }
}

/// How the rows are split between training and testing, and the seed.
struct SplitSettings: Sendable, Equatable, Codable {
    /// "random", "ts", "month_ts" or "season_ts".
    var method = "random"
    var trainFraction = 0.75
    var seed = 7_654_321

    var problem: (String, String)? {
        if !(trainFraction > 0 && trainFraction < 1) {
            return ("The training share must lie between 0 and 1", "训练占比必须在 0 与 1 之间")
        }
        if seed < 0 { return ("The seed cannot be negative", "随机种子不能为负") }
        return nil
    }
}

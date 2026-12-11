import Foundation

/// LightGBM random-search settings.
struct LightGBMSettings: Sendable, Equatable, Codable {
    var trials = 50, folds = 5, rounds = 1000, earlyStopping = 20
    var learningRateMin = 0.01, learningRateMax = 0.3
    var leavesMin: Int?, leavesMax: Int?
    var folding = "random"

    var modelConfig: [String: JSONValue] {
        var c: [String: JSONValue] = [
            "n_trials": .int(trials), "cv_folds": .int(folds), "nrounds": .int(rounds),
            "early_stopping_rounds": .int(earlyStopping),
            "learning_rate_min": .double(learningRateMin), "learning_rate_max": .double(learningRateMax),
            "cv_strategy": .string(folding),
        ]
        if let leavesMin { c["num_leaves_min"] = .int(leavesMin) }
        if let leavesMax { c["num_leaves_max"] = .int(leavesMax) }
        return c
    }

    var problem: (String, String)? {
        if trials < 1 { return ("Search trials must be at least 1", "搜索次数至少为 1") }
        if folds < 2 { return ("CV folds must be at least 2", "交叉验证折数至少为 2") }
        if rounds < 1 { return ("Boosting rounds must be at least 1", "提升轮数至少为 1") }
        if earlyStopping < 0 { return ("Early stopping cannot be negative", "早停轮数不能为负") }
        if learningRateMin <= 0 || learningRateMax < learningRateMin {
            return ("The learning rate needs 0 < lowest ≤ highest", "学习率需满足 0 < 下限 ≤ 上限")
        }
        if let low = leavesMin, low < 2 { return ("A tree needs at least 2 leaves", "每棵树至少 2 个叶子") }
        if let high = leavesMax, high <= max(leavesMin ?? 1, 1) {
            return ("The most leaves must exceed the fewest", "叶子数上限必须大于下限")
        }
        return nil
    }
}

/// FLAML AutoML search settings.
struct FlamlSettings: Sendable, Equatable, Codable {
    static let learners = ["lgbm", "xgboost", "xgb_limitdepth", "rf", "extra_tree", "histgb"]
    var trials = 30
    var estimators: Set<String> = ["lgbm"]
    var metric = "r2", validation = "auto"

    var estimatorList: [String] { Self.learners.filter(estimators.contains) }

    var modelConfig: [String: JSONValue] {
        ["max_iter": .int(trials), "estimator_list": .array(estimatorList.map { .string($0) }),
         "metric": .string(metric), "cv_strategy": .string(validation)]
    }

    var problem: (String, String)? {
        if trials < 1 { return ("Search trials must be at least 1", "搜索次数至少为 1") }
        if estimatorList.isEmpty { return ("Tick at least one learner", "请至少勾选一个学习器") }
        return nil
    }
}

/// Train/test split, random seed, and training CPU cores (0 = auto).
struct SplitSettings: Sendable, Equatable, Codable {
    var method = "random"
    var trainFraction = 0.75
    var seed = 7_654_321
    var cores = 0

    init(method: String = "random", trainFraction: Double = 0.75, seed: Int = 7_654_321, cores: Int = 0) {
        self.method = method
        self.trainFraction = trainFraction
        self.seed = seed
        self.cores = cores
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.method = try c.decodeIfPresent(String.self, forKey: .method) ?? "random"
        self.trainFraction = try c.decodeIfPresent(Double.self, forKey: .trainFraction) ?? 0.75
        self.seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 7_654_321
        self.cores = try c.decodeIfPresent(Int.self, forKey: .cores) ?? 0
    }

    var problem: (String, String)? {
        if !(trainFraction > 0 && trainFraction < 1) {
            return ("The training share must lie between 0 and 1", "训练占比必须在 0 与 1 之间")
        }
        if seed < 0 { return ("The seed cannot be negative", "随机种子不能为负") }
        if cores < 0 || cores > 256 { return ("CPU cores must be between 0 (auto) and 256", "CPU 核数需在 0（自动）至 256 之间") }
        return nil
    }
}

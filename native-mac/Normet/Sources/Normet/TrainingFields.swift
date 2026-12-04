import SwiftUI

// MARK: - Training settings

/// The settings of LightGBM's random search, the less used ones folded away.
struct LightGBMFields: View {
    @Bindable var model: AppModel
    @State private var more = false

    private var language: Language { model.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            let trials = language.text("Search trials", "搜索次数")
            FormRow(
                trials,
                help: language.text(
                    "Hyperparameter sets tried by random search, each cross-validated. More is slower.",
                    "随机搜索尝试的超参数组数，每组都做交叉验证。次数越多耗时越长。")
            ) {
                NumberStepper(label: trials, value: $model.lightgbm.trials, range: 1...500)
            }
            let folds = language.text("CV folds", "交叉验证折数")
            FormRow(folds) {
                NumberStepper(label: folds, value: $model.lightgbm.folds, range: 2...20)
            }
            let rounds = language.text("Boosting rounds", "提升轮数")
            FormRow(
                rounds,
                help: language.text("The most trees a model may grow.", "模型最多生长的树数。")
            ) {
                NumberStepper(
                    label: rounds, value: $model.lightgbm.rounds, range: 50...20_000, step: 50)
            }
            let early = language.text("Early stopping", "早停轮数")
            FormRow(
                early,
                help: language.text(
                    "Stop after this many rounds without improvement; 0 turns it off.",
                    "连续这么多轮没有改进即停止；0 表示关闭。")
            ) {
                NumberStepper(
                    label: early, value: $model.lightgbm.earlyStopping, range: 0...500, step: 5)
            }
            DisclosureGroup(language.text("More parameters", "更多参数"), isExpanded: $more) {
                VStack(alignment: .leading, spacing: 12) {
                    learningRate
                    leaves
                    FormRow(
                        language.text("Folds", "折划分"),
                        help: language.text(
                            "Blocked folds are contiguous in time, so neighbouring hours do not sit on both sides.",
                            "时间分块的各折在时间上连续，相邻时刻不会同时出现在训练与验证两侧。")
                    ) {
                        Segments(
                            label: language.text("Folds", "折划分"),
                            selection: $model.lightgbm.folding,
                            options: [
                                ("random", language.text("Random", "随机")),
                                ("blocked", language.text("Blocked in time", "时间分块")),
                            ])
                    }
                }
                .padding(.top, 10)
            }
        }
    }

    private var learningRate: some View {
        FormRow(
            language.text("Learning rate", "学习率"),
            help: language.text(
                "Each trial draws one from this range.", "每次试验在此范围内抽取一个值。")
        ) {
            HStack(spacing: 8) {
                DecimalField(
                    label: language.text("Lowest learning rate", "学习率下限"),
                    value: $model.lightgbm.learningRateMin)
                Text("–").foregroundStyle(.secondary)
                DecimalField(
                    label: language.text("Highest learning rate", "学习率上限"),
                    value: $model.lightgbm.learningRateMax)
            }
        }
    }

    private var leaves: some View {
        FormRow(
            language.text("Leaves per tree", "每棵树叶子数"),
            help: language.text(
                "Left empty, the engine sets the range from the number of rows.",
                "留空时由引擎根据行数确定范围。")
        ) {
            HStack(spacing: 8) {
                OptionalNumberField(
                    label: language.text("Fewest leaves", "叶子数下限"),
                    prompt: language.text("auto", "自动"), value: $model.lightgbm.leavesMin)
                Text("–").foregroundStyle(.secondary)
                OptionalNumberField(
                    label: language.text("Most leaves", "叶子数上限"),
                    prompt: language.text("auto", "自动"), value: $model.lightgbm.leavesMax)
            }
        }
    }
}

/// The settings of FLAML's AutoML search.
struct FlamlFields: View {
    @Bindable var model: AppModel
    @State private var more = false

    private var language: Language { model.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            let trials = language.text("Search trials", "搜索次数")
            FormRow(
                trials,
                help: language.text(
                    "Configurations the AutoML search may try. A count, not a clock, so a rerun finds the same model.",
                    "AutoML 搜索可尝试的配置数。按次数而非时间限制，重复运行得到同一模型。")
            ) {
                NumberStepper(label: trials, value: $model.flaml.trials, range: 1...500, step: 5)
            }
            FormRow(
                language.text("Learners", "学习器"),
                help: language.text(
                    "The search shares its trials among the ticked learners; lgbm alone is the fastest.",
                    "搜索次数在勾选的学习器之间分配；只选 lgbm 最快。")
            ) {
                Flow(spacing: 6) {
                    ForEach(FlamlSettings.learners, id: \.self) { name in
                        ToggleChip(
                            text: name, on: model.flaml.estimators.contains(name),
                            help: meaning(of: name)
                        ) {
                            if model.flaml.estimators.contains(name) {
                                model.flaml.estimators.remove(name)
                            } else {
                                model.flaml.estimators.insert(name)
                            }
                        }
                    }
                }
            }
            FormRow(language.text("Metric", "优化指标")) {
                Segments(
                    label: language.text("Metric", "优化指标"), selection: $model.flaml.metric,
                    options: [("r2", "R²"), ("rmse", "RMSE"), ("mae", "MAE")])
            }
            DisclosureGroup(language.text("More parameters", "更多参数"), isExpanded: $more) {
                FormRow(
                    language.text("Validation", "验证方式"),
                    help: language.text(
                        "How the search scores a configuration. Blocked and time order keep neighbouring hours apart.",
                        "搜索如何评价一个配置。时间分块与时间顺序可避免相邻时刻分处训练与验证两侧。")
                ) {
                    Segments(
                        label: language.text("Validation", "验证方式"),
                        selection: $model.flaml.validation,
                        options: [
                            ("auto", language.text("Automatic", "自动")),
                            ("random", language.text("Random", "随机")),
                            ("blocked", language.text("Blocked", "时间分块")),
                            ("time", language.text("Time order", "时间顺序")),
                        ])
                }
                .padding(.top, 10)
            }
        }
    }

    private func meaning(of name: String) -> String {
        switch name {
        case "lgbm": "LightGBM"
        case "xgboost": "XGBoost"
        case "xgb_limitdepth": language.text("XGBoost, depth-limited", "限制深度的 XGBoost")
        case "rf": language.text("Random forest", "随机森林")
        case "extra_tree": language.text("Extra trees", "极端随机树")
        case "histgb":
            language.text("Histogram gradient boosting (scikit-learn)", "直方图梯度提升（scikit-learn）")
        default: ""
        }
    }
}

/// How the rows are shared between training and testing; both backends read it.
struct SplitFields: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    /// The share in whole per cent, so that stepping never leaves 0.8000000000000002.
    private var percent: Binding<Int> {
        Binding(
            get: { Int((model.split.trainFraction * 100).rounded()) },
            set: { model.split.trainFraction = Double($0) / 100 })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            FormRow(language.text("Data split", "数据划分"), help: splitHelp) {
                Segments(
                    label: language.text("Data split", "数据划分"), selection: $model.split.method,
                    options: [
                        ("random", language.text("Random", "随机")),
                        ("ts", language.text("Time order", "时间顺序")),
                        ("month_ts", language.text("By month", "按月")),
                        ("season_ts", language.text("By season", "按季节")),
                    ])
            }
            let share = language.text("Training share", "训练占比")
            FormRow(share) {
                HStack(spacing: 6) {
                    NumberStepper(label: share, value: percent, range: 10...95, step: 5)
                    Text("%").foregroundStyle(.secondary)
                }
            }
            let seed = language.text("Random seed", "随机种子")
            FormRow(seed) {
                TextField(seed, value: $model.split.seed, format: .number.grouping(.never))
                    .textFieldStyle(.roundedBorder)
                    .labelsHidden()
                    .monospacedDigit()
                    .frame(width: 112)
            }
        }
    }

    private var splitHelp: String {
        switch model.split.method {
        case "ts":
            language.text(
                "The earliest rows train the model and the latest test it.",
                "较早的数据用于训练，较晚的用于检验。")
        case "month_ts":
            language.text(
                "Each month's earlier rows train the model and its later rows test it.",
                "每个月内较早的数据用于训练，较晚的用于检验。")
        case "season_ts":
            language.text(
                "Each season's earlier rows train the model and its later rows test it.",
                "每个季节内较早的数据用于训练，较晚的用于检验。")
        default:
            language.text("Rows are drawn at random.", "随机抽取数据行。")
        }
    }
}

// MARK: - Number fields

/// A whole number, typed or stepped; a typed one is brought back into range.
struct NumberStepper: View {
    let label: String
    @Binding var value: Int
    let range: ClosedRange<Int>
    var step = 1

    var body: some View {
        HStack(spacing: 8) {
            TextField(label, value: $value, format: .number.grouping(.never))
                .textFieldStyle(.roundedBorder)
                .labelsHidden()
                .multilineTextAlignment(.trailing)
                .monospacedDigit()
                .frame(width: 72)
                .onSubmit { value = min(max(value, range.lowerBound), range.upperBound) }
            Stepper(label, value: $value, in: range, step: step)
                .labelsHidden()
        }
    }
}

struct DecimalField: View {
    let label: String
    @Binding var value: Double

    var body: some View {
        TextField(label, value: $value, format: .number.precision(.significantDigits(1...6)))
            .textFieldStyle(.roundedBorder)
            .labelsHidden()
            .multilineTextAlignment(.trailing)
            .monospacedDigit()
            .frame(width: 72)
            .accessibilityLabel(label)
    }
}

/// A whole number that may be left to the engine.
struct OptionalNumberField: View {
    let label: String
    let prompt: String
    @Binding var value: Int?

    var body: some View {
        TextField(label, value: $value, format: .number.grouping(.never), prompt: Text(prompt))
            .textFieldStyle(.roundedBorder)
            .labelsHidden()
            .multilineTextAlignment(.trailing)
            .monospacedDigit()
            .frame(width: 72)
            .accessibilityLabel(label)
    }
}

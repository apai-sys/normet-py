import SwiftUI

struct LightGBMFields: View {
    @Bindable var model: AppModel
    @State private var more = false
    private var L: Language { model.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StepperRow(label: L.text("Search trials", "搜索次数"), value: $model.lightgbm.trials, range: 1...500,
                       help: L.text("Hyperparameter sets tried by random search, each cross-validated. More is slower.", "随机搜索尝试的超参数组数，每组都做交叉验证。次数越多耗时越长。"))
            StepperRow(label: L.text("CV folds", "交叉验证折数"), value: $model.lightgbm.folds, range: 2...20)
            StepperRow(label: L.text("Boosting rounds", "提升轮数"), value: $model.lightgbm.rounds, range: 50...20_000, step: 50,
                       help: L.text("The most trees a model may grow.", "模型最多生长的树数。"))
            StepperRow(label: L.text("Early stopping", "早停轮数"), value: $model.lightgbm.earlyStopping, range: 0...500, step: 5,
                       help: L.text("Stop after this many rounds without improvement; 0 turns it off.", "连续这么多轮没有改进即停止；0 表示关闭。"))
            DisclosureGroup(L.text("More parameters", "更多参数"), isExpanded: $more) {
                VStack(alignment: .leading, spacing: 12) {
                    FormRow(L.text("Learning rate", "学习率"), help: L.text("Each trial draws one from this range.", "每次试验在此范围内抽取一个值。")) {
                        HStack(spacing: 8) {
                            DecimalField(label: L.text("Lowest learning rate", "学习率下限"), value: $model.lightgbm.learningRateMin)
                            Text("–").foregroundStyle(.secondary)
                            DecimalField(label: L.text("Highest learning rate", "学习率上限"), value: $model.lightgbm.learningRateMax)
                        }
                    }
                    FormRow(L.text("Leaves per tree", "每棵树叶子数"), help: L.text("Left empty, the engine sets the range from the number of rows.", "留空时由引擎根据行数确定范围。")) {
                        HStack(spacing: 8) {
                            OptionalNumberField(label: L.text("Fewest leaves", "叶子数下限"), prompt: L.text("auto", "自动"), value: $model.lightgbm.leavesMin)
                            Text("–").foregroundStyle(.secondary)
                            OptionalNumberField(label: L.text("Most leaves", "叶子数上限"), prompt: L.text("auto", "自动"), value: $model.lightgbm.leavesMax)
                        }
                    }
                    SegmentRow(label: L.text("Folds", "折划分"),
                               help: L.text("Blocked folds are contiguous in time, so neighbouring hours do not sit on both sides. Auto uses them when the rows carry dates.", "时间分块的各折在时间上连续，相邻时刻不会同时出现在训练与验证两侧。数据带日期时，自动即为时间分块。"),
                               selection: $model.lightgbm.folding,
                               options: [("auto", L.text("Auto", "自动")), ("random", L.text("Random", "随机")), ("blocked", L.text("Blocked in time", "时间分块"))])
                }.padding(.top, 10)
            }
        }
    }
}

struct FlamlFields: View {
    @Bindable var model: AppModel
    @State private var more = false
    private var L: Language { model.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            StepperRow(label: L.text("Search trials", "搜索次数"), value: $model.flaml.trials, range: 1...500, step: 5,
                       help: L.text("Configurations the AutoML search may try. A count, not a clock, so a rerun finds the same model.", "AutoML 搜索可尝试的配置数。按次数而非时间限制，重复运行得到同一模型。"))
            FormRow(L.text("Learners", "学习器"),
                    help: L.text("The search shares its trials among the ticked learners; lgbm alone is the fastest.", "搜索次数在勾选的学习器之间分配；只选 lgbm 最快。")) {
                Flow(spacing: 6) {
                    ForEach(FlamlSettings.learners, id: \.self) { name in
                        ToggleChip(text: name, on: model.flaml.estimators.contains(name), help: meaning(of: name)) {
                            if model.flaml.estimators.contains(name) { model.flaml.estimators.remove(name) }
                            else { model.flaml.estimators.insert(name) }
                        }
                    }
                }
            }
            SegmentRow(label: L.text("Metric", "优化指标"), selection: $model.flaml.metric,
                       options: [("r2", "R²"), ("rmse", "RMSE"), ("mae", "MAE")])
            DisclosureGroup(L.text("More parameters", "更多参数"), isExpanded: $more) {
                SegmentRow(label: L.text("Validation", "验证方式"),
                           help: L.text("How the search scores a configuration. Blocked and time order keep neighbouring hours apart.", "搜索如何评价一个配置。时间分块与时间顺序可避免相邻时刻分处训练与验证两侧。"),
                           selection: $model.flaml.validation,
                           options: [("auto", L.text("Automatic", "自动")), ("random", L.text("Random", "随机")),
                                     ("blocked", L.text("Blocked", "时间分块")), ("time", L.text("Time order", "时间顺序"))])
                    .padding(.top, 10)
            }
        }
    }

    private func meaning(of name: String) -> String {
        switch name {
        case "lgbm": "LightGBM"; case "xgboost": "XGBoost"
        case "xgb_limitdepth": L.text("XGBoost, depth-limited", "限制深度的 XGBoost")
        case "rf": L.text("Random forest", "随机森林"); case "extra_tree": L.text("Extra trees", "极端随机树")
        case "histgb": L.text("Histogram gradient boosting (scikit-learn)", "直方图梯度提升（scikit-learn）")
        default: ""
        }
    }
}

struct SplitFields: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    private var percent: Binding<Int> {
        Binding(get: { Int((model.split.trainFraction * 100).rounded()) }, set: { model.split.trainFraction = Double($0) / 100 })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            SegmentRow(label: L.text("Data split", "数据划分"), help: splitHelp, selection: $model.split.method,
                       options: [("random", L.text("Random", "随机")), ("ts", L.text("Time order", "时间顺序")),
                                 ("month_ts", L.text("By month", "按月")), ("season_ts", L.text("By season", "按季节"))])
            StepperRow(label: L.text("Training share", "训练占比"), value: percent, range: 10...95, step: 5, unit: "%")
            let seed = L.text("Random seed", "随机种子")
            FormRow(seed) {
                TextField(seed, value: $model.split.seed, format: .number.grouping(.never))
                    .textFieldStyle(.roundedBorder).labelsHidden().monospacedDigit().frame(width: 112)
            }
            if !model.usesWorldModel {
                let avail = max(1, ProcessInfo.processInfo.processorCount)
                StepperRow(
                    label: L.text("CPU cores", "CPU 核数"),
                    value: $model.split.cores,
                    range: 0...max(64, avail),
                    unit: model.split.cores == 0
                        ? L.text("auto (\(avail) detected)", "自动（本机 \(avail) 核）")
                        : L.text("cores", "核"),
                    help: L.text(
                        "CPU threads used for model training and walk-forward CV. 0 = auto (LightGBM up to 8 cores; FLAML uses cpu_count − 1, up to 8).",
                        "模型训练与前向交叉验证使用的 CPU 线程数。0 = 自动（LightGBM 最多 8 核；FLAML 为总核数 − 1，最多 8 核）。"
                    )
                )
            }
        }
    }

    private var splitHelp: String {
        switch model.split.method {
        case "ts": L.text("The earliest rows train the model and the latest test it.", "较早的数据用于训练，较晚的用于检验。")
        case "month_ts": L.text("Each month's earlier rows train the model and its later rows test it.", "每个月内较早的数据用于训练，较晚的用于检验。")
        case "season_ts": L.text("Each season's earlier rows train the model and its later rows test it.", "每个季节内较早的数据用于训练，较晚的用于检验。")
        default: L.text("Rows are drawn at random.", "随机抽取数据行。")
        }
    }
}

// MARK: - Number fields

struct NumberStepper: View {
    let label: String
    @Binding var value: Int
    let range: ClosedRange<Int>
    var step = 1
    var body: some View {
        HStack(spacing: 8) {
            TextField(label, value: $value, format: .number.grouping(.never))
                .textFieldStyle(.roundedBorder).labelsHidden().multilineTextAlignment(.trailing)
                .monospacedDigit().frame(width: 72)
                .onSubmit { value = min(max(value, range.lowerBound), range.upperBound) }
            Stepper(label, value: $value, in: range, step: step).labelsHidden()
        }
    }
}

struct DecimalField: View {
    let label: String
    @Binding var value: Double
    var body: some View {
        TextField(label, value: $value, format: .number.precision(.significantDigits(1...6)))
            .textFieldStyle(.roundedBorder).labelsHidden().multilineTextAlignment(.trailing)
            .monospacedDigit().frame(width: 72).accessibilityLabel(label)
    }
}

struct OptionalNumberField: View {
    let label, prompt: String
    @Binding var value: Int?
    var body: some View {
        TextField(label, value: $value, format: .number.grouping(.never), prompt: Text(prompt))
            .textFieldStyle(.roundedBorder).labelsHidden().multilineTextAlignment(.trailing)
            .monospacedDigit().frame(width: 72).accessibilityLabel(label)
    }
}

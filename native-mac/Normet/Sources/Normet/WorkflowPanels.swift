import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Model

/// What is fitted (the target and the predictors) and how it is trained. This page
/// only trains; the model is applied on Normalise.
struct ModelPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if model.table == nil {
                NeedsTableCard(model: model)
            } else {
                variables
                training
                TrainedModelCard(model: model)
                CVCard(model: model)
            }
        }
    }

    /// Calendar columns are ticked in their own group, so they are not offered here.
    private var candidates: [FieldSummary] {
        (model.table?.numericFields ?? []).filter {
            $0.name != model.target && !AppModel.calendarVariables.contains($0.name)
        }
    }

    private var variables: some View {
        Card(
            language.text("Variables", "变量"),
            subtitle: language.text(
                "Choose the column to explain and the variables the model predicts it from.",
                "选择要解释的目标列，以及模型用来预测它的变量。")
        ) {
            FormRow(language.text("Target", "目标")) {
                Picker(language.text("Target", "目标"), selection: $model.target) {
                    ForEach(model.table?.numericFields ?? []) { field in
                        Text(field.name).tag(field.name)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 260)
            }
            Rule()
            FormRow(language.text("Covariates", "协变量")) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        Button(language.text("All", "全选")) {
                            model.covariates = Set(candidates.map(\.name))
                        }
                        Button(language.text("Meteorology only", "仅气象")) {
                            model.covariates = Set(
                                candidates.filter { $0.role == "met" }.map(\.name))
                        }
                        Button(language.text("None", "清空")) { model.covariates = [] }
                        Spacer(minLength: 0)
                        Text(
                            language.text(
                                "\(model.covariateList.count) of \(candidates.count) chosen",
                                "已选 \(model.covariateList.count) / \(candidates.count)")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    .controlSize(.small)
                    CovariateChips(model: model, fields: candidates)
                    Divider()
                    if model.usesWorldModel {
                        Text(
                            language.text(
                                "The world model builds its own calendar terms (trend, daily and weekly cycles, and an annual cycle for records of 180 days or more), so no time variables are chosen.",
                                "世界模型自行构造日历项（趋势、日周期、周周期，记录不少于 180 天时另有年周期），无需选择时间变量。")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    } else {
                        timeVariables
                    }
                }
            }
        }
    }

    /// The calendar predictors: fitted on when ticked, never resampled.
    private var timeVariables: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text(language.text("Time variables", "时间变量"))
                    .font(.callout.weight(.medium))
                Button(language.text("All", "全选")) {
                    model.timeVariables = Set(AppModel.calendarVariables)
                }
                Button(language.text("None", "清空")) { model.timeVariables = [] }
                Spacer(minLength: 0)
                Text(
                    language.text(
                        "\(model.timeList.count) of \(AppModel.calendarVariables.count) chosen",
                        "已选 \(model.timeList.count) / \(AppModel.calendarVariables.count)")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            .controlSize(.small)
            TimeVariableChips(model: model)
            Text(
                language.text(
                    "Derived from the timestamps and learned from like any covariate. What is resampled is chosen on Normalise.",
                    "由时间戳派生，与协变量一样作为模型的预测变量。哪些变量参与重采样在“归一化”页选择。")
            )
            .font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            if model.timeList.isEmpty {
                Notice(
                    language.text("No time variables chosen", "未选择时间变量"),
                    message: language.text(
                        "The model learns from the covariates alone. If every one of them is resampled, the normalised series will be nearly flat.",
                        "模型只能从协变量中学习。如果它们全部参与重采样，归一化序列将接近一条平线。"),
                    tone: .warning)
            }
        }
    }

    private var training: some View {
        Card(
            language.text("Fit", "拟合"),
            subtitle: language.text(
                "The machine-learning backend and its parameters.", "机器学习后端及其参数。")
        ) {
            FormRow(language.text("Backend", "后端")) {
                Segments(
                    label: language.text("Backend", "后端"), selection: $model.backend,
                    options: [
                        ("lightgbm", "LightGBM"), ("flaml", "FLAML AutoML"),
                        (
                            FitSettings.worldModel,
                            language.text("World model (fast track)", "世界模型（快轨）")
                        ),
                    ])
            }
            Rule()
            if model.usesWorldModel {
                Text(
                    language.text(
                        "Fits in milliseconds, with no hyperparameter search. Normalisation averages the model over the weather without random draws, so a rerun gives the same series. The saved model is fitted to all rows; its held-out skill comes from a second fit to the training share below.",
                        "毫秒级拟合，无需超参数搜索。归一化时对天气取平均且不做随机抽样，重复运行得到相同序列。保存的模型用全部数据行拟合；留出集指标来自按下方训练比例做的另一次拟合。")
                )
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            } else if model.backend == "flaml" {
                FlamlFields(model: model)
            } else {
                LightGBMFields(model: model)
            }
            Rule()
            SplitFields(model: model)
            if !model.trainingIsDefault {
                HStack {
                    Spacer(minLength: 0)
                    Button {
                        endEditing()
                        model.restoreTrainingDefaults()
                    } label: {
                        Label(
                            language.text("Restore defaults", "恢复默认值"),
                            systemImage: "arrow.counterclockwise")
                    }
                    .controlSize(.small)
                }
            }
            Rule()
            ActionRow(
                title: language.text("Train model", "训练模型"),
                hint: hint,
                shortcut: "⌘R",
                running: model.busy,
                disabled: !model.canFit
            ) {
                endEditing()
                Task { await model.runTrain() }
            }
        }
    }

    private var hint: String {
        if model.busy { return language.text("A job is running", "有任务正在运行") }
        if model.target.isEmpty { return language.text("Choose a target", "请选择目标列") }
        if model.tablePath == nil { return language.text("Open a table first", "请先打开表格") }
        if model.covariateList.isEmpty {
            return language.text("Choose at least one covariate", "请至少选择一个协变量")
        }
        if let problem = model.trainingProblem {
            return language.text(problem.0, problem.1)
        }
        return ""
    }
}

/// The saved model: how well it predicts the rows it did not see, and what it was
/// fitted on.
struct TrainedModelCard: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        if let trained = model.trained {
            Card(
                language.text("Trained model", "已训练模型"),
                subtitle: "\(trained.settings.target) · "
                    + trained.settings.summary(language)
            ) {
                if model.modelIsStale {
                    Notice(
                        language.text(
                            "The settings above have changed since this model was trained",
                            "上方设置在该模型训练之后有改动"),
                        message: language.text(
                            "Train again to use them. Until then Normalise uses this model.",
                            "重新训练后生效。在此之前“归一化”页仍使用该模型。"),
                        tone: .warning)
                }
                statistics
                ValueRow(
                    label: language.text("Predictors", "预测变量"),
                    value: trained.settings.predictors.joined(separator: ", "), mono: true)
                HStack(spacing: 12) {
                    Button {
                        model.panel = .normalise
                    } label: {
                        Label(
                            language.text("Go to Normalise", "前往归一化"),
                            systemImage: Panel.normalise.symbol)
                    }
                    .prominent()
                    .controlSize(.large)
                    Spacer(minLength: 0)
                    PathChip(
                        path: trained.runPath,
                        revealLabel: language.text("Show in Finder", "在访达中显示"))
                }
            }
        }
    }

    @ViewBuilder private var statistics: some View {
        if let test = model.statistic("testing") {
            let train = model.statistic("training")
            TileGrid(minimum: 140) {
                tile(language.text("Held-out R²", "留出集 R²"), test.r2, train?.r2, "%.3f")
                tile(language.text("Held-out RMSE", "留出集 RMSE"), test.rmse, train?.rmse, "%.4g")
                tile(language.text("Held-out bias", "留出集偏差"), test.bias, train?.bias, "%.3g")
                StatTile(
                    label: language.text("Held-out rows", "留出行数"),
                    value: test.rows?.formatted() ?? "—",
                    detail: train?.rows.map {
                        language.text("training \($0.formatted())", "训练 \($0.formatted())")
                    } ?? "")
            }
        }
    }

    private func tile(_ label: String, _ test: Double?, _ train: Double?, _ format: String)
        -> StatTile
    {
        func text(_ value: Double?) -> String {
            value.map { String(format: format, $0) } ?? "—"
        }
        return StatTile(
            label: label, value: text(test),
            detail: train == nil
                ? "" : language.text("training \(text(train))", "训练 \(text(train))"))
    }
}

/// Walk-forward validation of the same fit: time-ordered folds, each trained on
/// the past and tested on the block after it. A random split can be flattered by
/// neighbouring hours landing on both sides; the folds cannot.
struct CVCard: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Card(
            language.text("Walk-forward validation", "前向验证"),
            subtitle: language.text(
                "Refit the same model fold by fold on the past, test on the block that follows, and compare with the random split's R².",
                "按时间顺序逐折重拟合：只用过去训练、紧随其后的区块检验，并与随机切分的 R² 对比。")
        ) {
            HStack(spacing: 18) {
                NumberStepper(
                    label: language.text("Folds", "折数"), value: $model.cvFolds,
                    range: 2...12)
                HStack(spacing: 8) {
                    Text(language.text("Gap", "间隔")).foregroundStyle(.secondary)
                    NumberStepper(
                        label: language.text("Gap", "间隔"), value: $model.cvGap,
                        range: 0...336)
                }
                Spacer(minLength: 0)
                Text(
                    language.text(
                        "\(model.cvFolds) folds · gap \(model.cvGap) rows",
                        "\(model.cvFolds) 折 · 间隔 \(model.cvGap) 行")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            if model.usesWorldModel {
                Text(
                    language.text(
                        "normet cv accepts the LightGBM and FLAML backends only; switch the backend on the Fit card to validate here.",
                        "normet cv 只接受 LightGBM 与 FLAML 后端；请在上方“拟合”卡片切换后端后再验证。")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            }
            Rule()
            ActionRow(
                title: language.text("Run the folds", "运行前向验证"),
                symbol: "arrow.triangle.2.circlepath",
                hint: cvHint,
                running: model.busy,
                disabled: !model.canFit || model.usesWorldModel || model.busy
            ) {
                Task { await model.runCV() }
            }
            if !model.cvR2.isEmpty {
                Rule()
                if let verdict {
                    Notice(verdict.title, message: verdict.message, tone: verdict.tone)
                }
                Chart(Array(model.cvR2.enumerated()), id: \.offset) { item in
                    BarMark(
                        x: .value("Fold", "F\(item.offset + 1)"),
                        y: .value("R²", item.element)
                    )
                    .foregroundStyle(item.element < 0 ? Theme.serious : Theme.accent)
                    .cornerRadius(3)
                }
                .chartYAxisLabel(language.text("Held-out R²", "留出集 R²"))
                .frame(height: 150)
            }
            if !model.cvReading.isEmpty {
                MonoBlock(text: model.cvReading)
            }
        }
    }

    private var cvHint: String {
        if model.busy { return language.text("A job is running", "有任务正在运行") }
        if model.usesWorldModel {
            return language.text("Not available for the world model", "世界模型不适用")
        }
        if model.tablePath == nil { return language.text("Open a table first", "请先打开表格") }
        if model.target.isEmpty { return language.text("Choose a target", "请选择目标列") }
        if model.covariateList.isEmpty {
            return language.text("Choose at least one covariate", "请至少选择一个协变量")
        }
        return ""
    }

    /// The verdict the Qt app draws: a random split more than 0.1 R² ahead of the
    /// folds' median is flattered by its neighbours; otherwise the folds' own level
    /// decides.
    private var verdict: (title: String, message: String, tone: Tone)? {
        guard let median = model.cvMedianR2 else { return nil }
        let text = String(format: "%.3f", median)
        let numbers: String
        if let holdout = model.cvHoldoutR2 {
            numbers = language.text(
                "Median fold R² \(text); random-split held-out R² \(String(format: "%.3f", holdout)).",
                "各折 R² 中位数 \(text)；随机切分留出集 R² \(String(format: "%.3f", holdout))。")
        } else {
            numbers = language.text(
                "Median fold R² \(text).", "各折 R² 中位数 \(text)。")
        }
        if model.cvFlattersModel {
            return (
                language.text("The random split flatters the model", "随机切分高估了模型"),
                numbers
                    + " "
                    + language.text(
                        "Neighbouring hours were in both parts of the split. Trust the folds.",
                        "相邻小时同时落在切分的两侧。请以前向折为准。"),
                .warning
            )
        }
        if median >= 0.7 {
            return (
                language.text("The folds agree with the split", "前向折与随机切分一致"),
                numbers, .good)
        }
        if median >= 0.5 {
            return (
                language.text("Moderate fold skill", "前向折技能中等"), numbers, .warning)
        }
        return (language.text("Weak fold skill", "前向折技能较弱"), numbers, .serious)
    }
}

/// The covariates as toggles that wrap: a glance shows what goes into the fit.
struct CovariateChips: View {
    @Bindable var model: AppModel
    let fields: [FieldSummary]

    var body: some View {
        Flow(spacing: 6) {
            ForEach(fields) { field in
                ToggleChip(
                    text: field.name,
                    on: model.covariates.contains(field.name),
                    help: field.role
                ) {
                    if model.covariates.contains(field.name) {
                        model.covariates.remove(field.name)
                    } else {
                        model.covariates.insert(field.name)
                    }
                }
            }
        }
    }
}

/// The calendar predictors as toggles, each named by the cycle it carries.
struct TimeVariableChips: View {
    @Bindable var model: AppModel

    var body: some View {
        Flow(spacing: 6) {
            ForEach(AppModel.calendarVariables, id: \.self) { name in
                ToggleChip(
                    text: name,
                    on: model.timeVariables.contains(name),
                    detail: Self.meaning(of: name, model.language)
                ) {
                    if model.timeVariables.contains(name) {
                        model.timeVariables.remove(name)
                    } else {
                        model.timeVariables.insert(name)
                    }
                }
            }
        }
    }

    /// The cycle a calendar variable carries; nothing for any other name.
    static func meaning(of name: String, _ language: Language) -> String {
        switch name {
        case "date_unix": language.text("trend", "长期趋势")
        case "day_julian": language.text("season", "季节")
        case "weekday": language.text("week", "周内")
        case "hour": language.text("day", "日内")
        default: ""
        }
    }
}

struct ToggleChip: View {
    let text: String
    let on: Bool
    var help: String = ""
    var detail: String = ""
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: on ? "checkmark.circle.fill" : "circle")
                    .imageScale(.small)
                    .foregroundStyle(on ? Theme.accent : Theme.mutedText)
                Text(text).font(.callout.monospaced())
                if !detail.isEmpty {
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(on ? Theme.accentWash : Theme.inset, in: Capsule())
            .overlay {
                Capsule().strokeBorder(on ? Theme.accent.opacity(0.45) : Theme.hairline)
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help(help)
        .accessibilityAddTraits(on ? [.isSelected] : [])
    }
}

/// The number of resample draws, typed or stepped.
struct SamplesStepper: View {
    @Bindable var model: AppModel

    var body: some View {
        NumberStepper(
            label: model.language.text("Resample draws", "重采样次数"), value: $model.samples,
            range: 5...1000, step: 5)
    }
}

/// The card a step shows before there is a table to work on.
struct NeedsTableCard: View {
    @Bindable var model: AppModel
    /// Where a result file can be read without a table.
    var offersResult = false

    var body: some View {
        EmptyCard(
            model.language.text("Open a table first", "请先打开表格"),
            symbol: "tablecells",
            message: model.language.text(
                "This step reads the table's columns.", "这一步需要读取表格的列。")
        ) {
            HStack(spacing: 10) {
                Button {
                    NormetFileActions.openDialog(model)
                } label: {
                    Label(model.language.text("Open a table…", "打开表格…"), systemImage: "folder")
                }
                .prominent()
                .controlSize(.large)
                if let first = model.examples.first {
                    Button(model.language.text("Use \(first.title)", "使用 \(first.title)")) {
                        Task { await model.load(example: first.key) }
                    }
                    .controlSize(.large)
                }
                if offersResult {
                    OpenResultButton(model: model)
                        .controlSize(.large)
                }
            }
        }
    }
}

/// The card a step shows while it waits for a normalised series.
struct NeedsSeriesCard: View {
    @Bindable var model: AppModel

    var body: some View {
        EmptyCard(
            model.language.text("No normalised series yet", "还没有归一化序列"),
            symbol: "waveform.path.ecg",
            message: model.language.text(
                "Normalise the table with a trained model, or open a result file a run wrote earlier.",
                "用训练好的模型对表格做归一化，或打开之前运行写出的结果文件。")
        ) {
            HStack(spacing: 10) {
                Button {
                    model.panel = .normalise
                } label: {
                    Label(
                        model.language.text("Go to Normalise", "前往归一化"),
                        systemImage: Panel.normalise.symbol)
                }
                .prominent()
                .controlSize(.large)
                OpenResultButton(model: model)
                    .controlSize(.large)
            }
        }
    }
}

struct OpenResultButton: View {
    @Bindable var model: AppModel

    var body: some View {
        Button {
            if let path = chooseFile([.commaSeparatedText]) {
                Task { await model.readResult(path) }
            }
        } label: {
            Label(
                model.language.text("Open a result CSV…", "打开结果 CSV…"),
                systemImage: "doc.badge.arrow.up")
        }
    }
}

/// A chart card with its row count.
struct SeriesCard: View {
    let title: String
    let payload: SeriesPayload
    let names: [String]
    let language: Language
    var context: Set<String> = SeriesChart.referenceNames
    var dashed: Set<String> = []
    /// What the drawn series are, said before the row counts.
    var detail: String = ""

    var body: some View {
        let counts = language.text(
            "\(payload.rows.formatted()) rows · \(payload.shown.formatted()) drawn",
            "\(payload.rows.formatted()) 行 · 绘制 \(payload.shown.formatted()) 点")
        Card(
            title,
            subtitle: detail.isEmpty ? counts : "\(detail) · \(counts)"
        ) {
            SeriesChart(
                payload: payload, names: names, language: language, context: context,
                dashed: dashed)
        } accessory: {
            Button {
                revealInFinder(payload.path)
            } label: {
                Image(systemName: "folder")
            }
            .buttonStyle(.borderless)
            .help(language.text("Show the file in Finder", "在访达中显示文件"))
            .accessibilityLabel(language.text("Show the file in Finder", "在访达中显示文件"))
        }
    }
}

/// The engine's own words about a result.
struct ReadingCard: View {
    let title: String
    let text: String
    let language: Language

    var body: some View {
        if !text.isEmpty {
            Card(title) {
                MonoBlock(text: text)
            } accessory: {
                CopyButton(
                    text: text, label: language.text("Copy", "复制"),
                    copiedLabel: language.text("Copied", "已复制"))
            }
        }
    }
}

// MARK: - Normalise

struct NormalisePanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if model.table != nil {
                NormaliseSetupCard(model: model)
                if model.zeroShotEngine { ChronosBacktestCard(model: model) }
            }
            if let series = model.series {
                PanelBar {
                    OpenResultButton(model: model)
                    Button {
                        Task { await model.readResult(series.path) }
                    } label: {
                        Label(language.text("Reload", "重新读取"), systemImage: "arrow.clockwise")
                    }
                    Spacer(minLength: 0)
                    PathChip(path: series.path)
                }
                if model.seriesIsFromEarlierModel {
                    Notice(
                        language.text(
                            "This series was made with an earlier model",
                            "该序列由此前的模型生成"),
                        message: language.text(
                            "Run Normalise again to use the model trained last.",
                            "重新运行归一化即可使用最新训练的模型。"),
                        tone: .warning)
                }
                SeriesCard(
                    title: language.text("Observed and normalised", "观测与归一化序列"),
                    payload: series,
                    names: series.drawable(["observed", "normalised", "factual"]),
                    language: language)
                ReadingCard(
                    title: language.text("The engine's reading", "引擎的解读"),
                    text: model.reading, language: language)
                separability
                mediationAuditCard
                eivAuditCard
            } else if model.table == nil {
                NeedsTableCard(model: model, offersResult: true)
            } else {
                EmptyCard(
                    language.text("No normalised series yet", "还没有归一化序列"),
                    symbol: Panel.normalise.symbol,
                    message: language.text(
                        "Run Normalise above, or open a result file a run wrote earlier.",
                        "运行上方的归一化，或打开之前运行写出的结果文件。")
                ) {
                    OpenResultButton(model: model)
                        .controlSize(.large)
                }
            }
        }
    }

    /// Whether the normalised series' counterfactual can be trusted: weather
    /// removed, residual meteorological structure, support and separability bounds.
    private var separability: some View {
        Card(
            language.text("Counterfactual separability", "反事实可分离性"),
            subtitle: language.text(
                "Before quoting a trend: how much weather was removed, whether the meteorology still explains what is left, and the residual separability bounds.",
                "引用趋势之前：去除了多少天气影响、剩余部分是否仍受气象解释，以及残差可分离性的界限。")
        ) {
            ActionRow(
                title: language.text("Check separability", "检查可分离性"),
                symbol: "checkmark.shield",
                hint: model.separabilityRun == nil
                    ? language.text(
                        "Needs the run archive that holds the model", "需要保存模型的运行档案")
                    : "",
                running: model.busy,
                disabled: model.separabilityRun == nil || model.normalisedPath == nil || model.busy
            ) {
                Task { await model.runDiagnose() }
            }
            HStack(spacing: 12) {
                ToggleChip(
                    text: language.text("Nonlinear weather response", "非线性气象响应"),
                    on: model.separabilityNonlinear,
                    help: language.text(
                        "Fits a second, nonlinear weather model to bound how much of the residual it explains; off reports the linear bound only.",
                        "再拟合一个非线性气象模型，给出残差可被解释的上界；关闭时只报告线性界限。")
                ) { model.separabilityNonlinear.toggle() }
                Text(language.text("Seed", "种子"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                NumberStepper(
                    label: language.text("Seed", "种子"),
                    value: $model.separabilitySeed, range: 0...999_999)
            }
            if !model.separabilityText.isEmpty {
                Rule()
                if !model.separabilityWarnings.isEmpty {
                    Notice(
                        language.text(
                            "\(model.separabilityWarnings.count) warnings",
                            "\(model.separabilityWarnings.count) 条警告"),
                        message: model.separabilityWarnings.joined(separator: "\n"),
                        tone: .warning)
                }
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Weather removed (linear)", "天气去除（线性）"),
                        value: model.separabilityWrf.map { String(format: "%.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("Warnings", "警告数"),
                        value: "\(model.separabilityWarnings.count)")
                }
                MonoBlock(text: model.separabilityText)
            }
        }
    }

    /// Trap 1: RKD / HDD / RDD audit for bidirectional temperature-driven emissions (T -> E -> Y).
    private var mediationAuditCard: some View {
        Card(
            language.text("Thermal mediation (T → E → Y)", "温度中介审计（T → E → Y）"),
            subtitle: language.text(
                "Regression Kink Design (RKD/HDD) separating non-smooth temperature-driven emissions from smooth physical/chemical temperature effects.",
                "通过拐点回归（RKD/HDD）分离非光滑的温度驱动排放（如冬季供暖）与光滑的物理/化学温度效应。")
        ) {
            ActionRow(
                title: language.text("Check mediation", "检查温度中介"),
                symbol: "thermometer.medium",
                hint: model.auditMediationParams() == nil
                    ? language.text(
                        "Needs a table with a temperature column (t2m / temp)",
                        "需要包含温度列（t2m / temp）的数据表")
                    : "",
                running: model.busy,
                disabled: model.auditMediationParams() == nil || model.busy
            ) {
                Task { await model.runAuditMediation() }
            }
            if !model.mediationAuditText.isEmpty {
                Rule()
                if !model.mediationAuditWarnings.isEmpty {
                    Notice(
                        language.text(
                            "Over-adjustment risk: \(model.mediationAuditRisk.uppercased())",
                            "过度调整风险：\(model.mediationAuditRisk.uppercased())"),
                        message: model.mediationAuditWarnings.joined(separator: "\n"),
                        tone: .warning)
                }
                MonoBlock(text: model.mediationAuditText)
            }
        }
    }

    /// Trap 3: zero-external-data diurnal well-mixed layer EIV leakage audit.
    private var eivAuditCard: some View {
        Card(
            language.text("Nocturnal BLH / EIV leakage", "夜间 BLH 测量误差审计（EIV）"),
            subtitle: language.text(
                "Contrasts afternoon convective boundary layer anchor trends (13:00–16:00 LT) against nocturnal SBL trends and stability-proxy residual leakage.",
                "对比午后充分混合层基准趋势（13:00–16:00）与夜间稳定边界层趋势，检验再分析 BLH 测量误差泄漏。")
        ) {
            ActionRow(
                title: language.text("Check EIV", "检查 EIV 泄漏"),
                symbol: "moon.stars",
                hint: model.normalisedPath == nil
                    ? language.text("Needs a normalised series", "需要先生成归一化序列")
                    : "",
                running: model.busy,
                disabled: model.auditEIVParams() == nil || model.busy
            ) {
                Task { await model.runAuditEIV() }
            }
            if !model.eivAuditText.isEmpty {
                Rule()
                if !model.eivAuditWarnings.isEmpty {
                    Notice(
                        language.text(
                            "EIV leakage severity: \(model.eivAuditSeverity.uppercased())",
                            "EIV 泄漏程度：\(model.eivAuditSeverity.uppercased())"),
                        message: model.eivAuditWarnings.joined(separator: "\n"),
                        tone: .warning)
                }
                MonoBlock(text: model.eivAuditText)
            }
        }
    }
}

/// How the series is normalised: the engine, the model behind it, the dataset and
/// the variables resampled, and how often.
struct NormaliseSetupCard: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }
    private var ownModel: Bool { model.normaliseFitsItsOwnModel }

    var body: some View {
        Card(
            language.text("Normalisation", "归一化"),
            subtitle: language.text(
                "Average the model's predictions over the values the chosen variables take, which removes their effect from the series.",
                "让所选变量取不同的值并对模型预测取平均，从序列中去掉它们的影响。")
        ) {
            FormRow(language.text("Method", "方法"), help: methodHelp) {
                if model.normaliseEngines.count > 3 {
                    // Five engines: a menu keeps every name readable, where a
                    // segmented control would truncate them.
                    Picker(language.text("Method", "方法"), selection: engine) {
                        ForEach(model.normaliseEngines, id: \.self) { name in
                            Text(title(of: name)).tag(name)
                        }
                    }
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .fixedSize()
                } else if model.normaliseEngines.count > 1 {
                    Segments(
                        label: language.text("Method", "方法"), selection: engine,
                        options: model.normaliseEngines.map { ($0, title(of: $0)) })
                } else {
                    Text(title(of: model.effectiveEngine))
                }
            }
            modelRow
            if model.zeroShotEngine {
                chronosControls
            }
            if model.effectiveEngine == "standard" || model.effectiveEngine == "crossfit" {
                FormRow(language.text("Integration", "积分法"), help: integrationHelp) {
                    VStack(alignment: .leading, spacing: 8) {
                        Segments(
                            label: language.text("Integration", "积分法"),
                            selection: integrationBinding, options: integrationOptions)
                        if model.effectiveIntegration == "fast" {
                            NumberStepper(
                                label: language.text("Strata", "分层数"),
                                value: $model.normaliseStrata, range: 20...400, step: 10)
                        }
                    }
                }
            }
            if model.effectiveEngine == "ox" {
                oxColumns
            }
            if model.effectiveEngine == "regime" {
                precursorTicks
            }
            if model.effectiveEngine == "path" {
                pathConditionalControls
            }
            if model.effectiveEngine == "tracer" {
                tracerRatioControls
            }
            if model.effectiveEngine == "simex" {
                simexControls
            }
            if model.effectiveEngine == "dml" {
                dmlOptions
            }
            if model.effectiveEngine == "crossfit" {
                FormRow(
                    language.text("Folds", "分块数"),
                    help: language.text(
                        "Contiguous temporal blocks, each predicted by a model fitted outside it with an embargo buffer on both sides; short emission events are not absorbed by their own folds.",
                        "连续时间块，每块由块外模型预测（两侧留隔离缓冲）；短时排放事件不会被自身所在块吸收。")
                ) {
                    NumberStepper(
                        label: language.text("Folds", "分块数"),
                        value: $model.crossfitFolds, range: 2...20, step: 1)
                }
            }
            if model.chemistryEngine {
                chemistryOptions
            }
            Rule()
            if model.tableOnlyEngine {
                ValueRow(
                    label: language.text("Resample from", "重采样数据"),
                    value: language.text(
                        "This table's own record", "当前数据表自身的记录"))
            } else {
                dataset
            }
            if !model.normalisePredictors.isEmpty {
                variables
            }
            if model.effectiveEngine == "mc" || model.chemistryEngine
                || model.effectiveEngine == "path"
            {
                FormRow(
                    language.text("Resample draws", "重采样次数"),
                    help: language.text(
                        "More draws reduce the Monte Carlo noise in the series and make the run longer.",
                        "次数越多，序列中的蒙特卡洛噪声越小，耗时越长。")
                ) {
                    SamplesStepper(model: model)
                }
            }
            if model.effectiveEngine == "standard" || model.effectiveEngine == "mc" {
                autoSampling
            }
            Rule()
            ActionRow(
                title: language.text("Normalise", "运行归一化"),
                hint: hint,
                shortcut: "⇧⌘R",
                running: model.busy,
                disabled: !model.canNormalise
            ) {
                endEditing()
                Task { await model.runNormalise() }
            }
        }
    }

    /// The picker shows what would run, and records what the analyst asks for.
    private var engine: Binding<String> {
        Binding(get: { model.effectiveEngine }, set: { model.normaliseEngine = $0 })
    }

    private var integrationBinding: Binding<String> {
        Binding(get: { model.effectiveIntegration }, set: { model.normaliseIntegration = $0 })
    }

    /// Exact quadrature is the world model's own integral; a tree model has no
    /// analytical route to offer.
    private var integrationOptions: [(value: String, title: String)] {
        var options = [
            ("auto", language.text("Auto", "自动")),
            ("fast", language.text("Fast", "快轨")),
        ]
        if model.trained?.settings.isWorldModel == true {
            options.append(("exact", language.text("Exact", "解析")))
        }
        return options
    }

    /// Adaptive sampling: batch after batch until the convergence criterion
    /// holds, instead of a fixed draw count.
    private var autoSampling: some View {
        Group {
            FormRow(
                language.text("Sampling", "抽样"),
                help: language.text(
                    "Stop when the Monte-Carlo convergence criterion holds instead of drawing a fixed count: batches of draws are added until the per-date relative standard error (or the global mean) stays inside the tolerance for several checks.",
                    "达到蒙特卡洛收敛判据即停止，而非固定抽样次数：逐批增加抽样，"
                        + "直到逐时刻相对标准误（或全局均值）连续数次落在容差内。")
            ) {
                Toggle(
                    language.text("Stop when converged", "收敛即停"),
                    isOn: $model.normaliseAuto
                )
                .toggleStyle(.switch)
            }
            if model.normaliseAuto {
                VStack(alignment: .leading, spacing: 8) {
                    Segments(
                        label: language.text("Criterion", "判据"),
                        selection: $model.normaliseConvergenceMetric,
                        options: [
                            ("series", language.text("Per-date RSE", "逐时刻 RSE")),
                            ("global", language.text("Global mean", "全局均值")),
                        ])
                    HStack(spacing: 12) {
                        TextField(
                            language.text("Tolerance (engine default)", "容差（留空取引擎默认）"),
                            text: $model.normaliseTolerance
                        )
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 180)
                        NumberStepper(
                            label: language.text("Checks", "连续检查"),
                            value: $model.normaliseStreak, range: 0...10, step: 1)
                    }
                    HStack(spacing: 12) {
                        NumberStepper(
                            label: language.text("Batch", "每批抽样"),
                            value: $model.normaliseBatchSize, range: 10...1000, step: 10)
                        NumberStepper(
                            label: language.text("Max", "最多抽样"),
                            value: $model.normaliseMaxSamples, range: 100...50000, step: 100)
                    }
                }
            }
        }
    }

    private var integrationHelp: String {
        switch model.effectiveIntegration {
        case "fast":
            language.text(
                "The weather is averaged over response-ranked strata, finer in the tails, with no random draws.",
                "按模型响应排序分层（两端更细）对天气取平均，不做随机抽样。")
        case "exact":
            language.text(
                "The world model's joint weather effect is integrated analytically by quantile quadrature.",
                "世界模型的联合气象效应按分位数求积解析积分。")
        default:
            language.text(
                "The engine's own route: the deterministic fast track where it applies, Monte Carlo only for options it cannot express.",
                "引擎自行选择：适用时走确定性快轨，只有快轨无法表达时才用蒙特卡洛。")
        }
    }

    private func title(of engine: String) -> String {
        switch engine {
        case "mc": language.text("Monte Carlo", "蒙特卡洛")
        case "dml": language.text("DML (out-of-fold)", "DML（样本外）")
        case "crossfit": language.text("Cross-fit (blocked)", "交叉拟合（分块）")
        case "ox": language.text("Ox–NOx", "Ox–NOx")
        case "regime": language.text("Regime", "体制条件")
        case "path": language.text("Path-conditional (T→E→Y)", "条件路径（保留温驱排放）")
        case "tracer": language.text("Tracer ratio", "示踪物比值消元")
        case "simex": language.text("SIMEX (EIV debias)", "SIMEX（误差去偏）")
        case "chronos": language.text("Chronos zero-shot", "Chronos 零样本")
        default: language.text("Fast track", "快轨")
        }
    }

    private var methodHelp: String {
        switch model.effectiveEngine {
        case "mc":
            language.text(
                "The trained model is held fixed and the variables are resampled at random.",
                "固定已训练的模型，对变量做随机重采样（蒙特卡洛）。")
        case "dml":
            language.text(
                "Double machine learning: each point is predicted by a model that did not see it.",
                "双重机器学习：每个点由未见过它的模型预测。")
        case "crossfit":
            language.text(
                "Temporally blocked out-of-fold normalisation: each block is predicted by a model that never saw it, so short emission events are not absorbed.",
                "时序分块样本外归一化：每块由从未见过它的模型预测，短时排放事件不会被吸收。")
        case "ox":
            language.text(
                "Conserved Ox–NOx: Ox = O3 + NO2 and NOx = NO + NO2 are de-weathered, and Ox is repartitioned by the meteorology-marginalised NO2 fraction.",
                "守恒 Ox–NOx：分别对 Ox = O3 + NO2 与 NOx = NO + NO2 去气象化，再按气象边缘化的 NO2 比例重新分配 Ox。")
        case "regime":
            language.text(
                "The target is de-weathered with the de-weathered trajectories of its primary tracers held fixed, keeping emission-driven regime changes.",
                "以一次示踪物去气象化后的轨迹为条件对目标物去气象化，保留排放驱动的体制变化。")
        case "path":
            language.text(
                "Fits all covariates, then resamples only pure dispersion variables conditionally on bidirectional thermal/radiative variables P(M_disp | M_dual), preserving T -> E -> Y emissions.",
                "拟合全部协变量，仅在热力/辐射变量条件下对纯扩散变量重采样 P(M_disp | M_dual)，保留温度驱动排放。")
        case "tracer":
            language.text(
                "Divides background-subtracted target excess by a co-emitted conservative tracer (CO, NOx, or Rn-222), algebraically cancelling dispersion and BLH measurement errors.",
                "将扣除本底后的目标增量除以共排保守示踪物（CO、NOx 或 Rn-222），直接代数消去物理扩散与 BLH 测量误差。")
        case "simex":
            language.text(
                "Simulation–Extrapolation (SIMEX): perturbs noisy reanalysis covariates at increasing error levels and extrapolates back to zero measurement error.",
                "模拟外推（SIMEX）：在递增噪声水平下扰动含噪再分析协变量并外推回零误差极限。")
        case "chronos":
            language.text(
                "Nothing is trained: the Chronos checkpoint conditions on the meteorology, which is marginalised by resampling. Needs the foundation extra.",
                "无需训练：Chronos 检查点以气象为条件，再通过重采样把气象边缘化。需要 foundation 附加依赖。")
        default:
            model.resamplesAllTogether
                ? language.text(
                    "The world model averages its weather response over the dataset by quadrature, without random draws.",
                    "世界模型对气象响应在数据集取值上做求积平均，不做随机抽样。")
                : language.text(
                    "The trained model is held fixed and averaged over representative rows of the dataset, without random draws: a rerun gives the same series.",
                    "固定已训练的模型，在数据集的代表性行上取平均，不做随机抽样：重复运行得到相同序列。")
        }
    }

    @ViewBuilder private var modelRow: some View {
        if model.zeroShotEngine {
            EmptyView()
        } else if ownModel {
            ValueRow(
                label: language.text("Model", "模型"),
                value: language.text(
                    "Fitted fold by fold with the settings on Model (\(model.fitSettings.summary(language)))",
                    "按“模型”页设置逐折拟合（\(model.fitSettings.summary(language))）"))
        } else if let trained = model.trained {
            ValueRow(
                label: language.text("Model", "模型"),
                value: "\(trained.settings.target) · \(trained.settings.summary(language))")
            if model.modelIsStale {
                Notice(
                    language.text(
                        "The settings on Model have changed since this model was trained",
                        "“模型”页的设置在该模型训练之后有改动"),
                    tone: .warning
                ) {
                    Button(language.text("Go to Model", "前往模型")) { model.panel = .model }
                }
            }
        } else {
            Notice(
                language.text("Train a model first", "请先训练模型"),
                message: language.text(
                    "Normalisation applies the model trained on the Model page.",
                    "归一化使用“模型”页训练的模型。"),
                tone: .accent
            ) {
                Button(language.text("Go to Model", "前往模型")) { model.panel = .model }
            }
        }
    }

    /// The species the Ox engine reads, and the unit their numbers are in.
    private var oxColumns: some View {
        FormRow(
            language.text("Species columns", "物种列"),
            help: language.text(
                "Ox = O3 + NO2 and NOx = NO + NO2 are read from these columns. Without an NO leg NOx is taken as NO2.",
                "Ox = O3 + NO2 与 NOx = NO + NO2 由这些列计算；没有 NO 列时 NOx 按 NO2 处理。")
        ) {
            VStack(alignment: .leading, spacing: 8) {
                columnMenu(language.text("O3", "O3"), $model.oxO3Column)
                columnMenu(language.text("NO2", "NO2"), $model.oxNO2Column)
                columnMenu(
                    language.text("NO", "NO"), $model.oxNOColumn,
                    placeholder: language.text("(none)", "（无）"))
                HStack(spacing: 8) {
                    Text(language.text("Units", "单位"))
                        .foregroundStyle(.secondary)
                        .frame(width: 52, alignment: .leading)
                    Segments(
                        label: language.text("Units", "单位"), selection: $model.oxUnit,
                        options: [("ug_m3", "µg m⁻³"), ("ppb", "ppb")])
                }
            }
        }
    }

    private func columnMenu(
        _ label: String, _ selection: Binding<String>, placeholder: String = "—"
    ) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .foregroundStyle(.secondary)
                .frame(width: 52, alignment: .leading)
            Picker(label, selection: selection) {
                Text(placeholder).tag("")
                ForEach(model.numericColumns, id: \.self) { name in
                    Text(name).tag(name)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .fixedSize()
            Spacer(minLength: 0)
        }
    }

    /// The DML engine's own settings: the variance reduction, the block
    /// resampling and the seasonal cutoff the fold split honours. Each is a
    /// dial the `do-all` command accepts but the job's defaults hide.
    private var dmlOptions: some View {
        FormRow(
            language.text("DML options", "DML 选项"),
            help: language.text(
                "Blocked out-of-fold fitting: how the folds are resampled and weighted. 0 keeps the engine's own values.",
                "分块样本外拟合：各折如何重采样与加权。0 表示使用引擎自身的值。")
        ) {
            VStack(alignment: .leading, spacing: 8) {
                ToggleChip(
                    text: language.text("Control variates", "控制变量"),
                    on: model.normaliseControlVariates,
                    help: language.text(
                        "Regress each Monte-Carlo draw on a control to cut the resampling variance.",
                        "把每次蒙特卡洛抽样对控制量回归，以降低重采样方差。")
                ) { model.normaliseControlVariates.toggle() }
                HStack(spacing: 10) {
                    Text(language.text("Blocks", "分块"))
                        .font(.caption).foregroundStyle(.secondary)
                    Segments(
                        label: language.text("Block resampling", "分块重采样"),
                        selection: $model.normaliseBlockMode,
                        options: [
                            ("independent", language.text("Independent", "独立")),
                            ("markov", language.text("Markov", "马尔可夫")),
                        ])
                    NumberStepper(
                        label: language.text("Block hours", "分块小时数"),
                        value: $model.normaliseBlockHours, range: 0...720, step: 6)
                    Text(language.text("block hours (0 = engine)", "分块小时（0=引擎）"))
                        .font(.caption).foregroundStyle(.secondary)
                }
                HStack(spacing: 10) {
                    DecimalField(
                        label: language.text("Cutoff days", "截断天数"),
                        value: $model.normaliseDMLCutoffDays)
                    Text(language.text("cutoff days (0 = engine)", "截断天数（0=引擎）"))
                        .font(.caption).foregroundStyle(.secondary)
                    NumberStepper(
                        label: language.text("Harmonics", "谐波数"),
                        value: $model.normaliseDMLHarmonics, range: 0...6)
                    Text(language.text("harmonics (0 = engine)", "谐波数（0=引擎）"))
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    /// The chemistry engines' shared fitting options: the fold count, the
    /// seasonal cutoff, the log space and whether the pairing tables are kept.
    private var chemistryOptions: some View {
        FormRow(
            language.text("Pairing", "配对"),
            help: language.text(
                "The chemical engines pair each hour with a weather-matched counterfactual. 0 keeps the engine's own folds and cutoff.",
                "化学引擎为每个小时配对气象匹配的反事实。0 表示沿用引擎自身的折数与截断。")
        ) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    Text(language.text("Deweathering engine", "去气象引擎"))
                        .font(.caption).foregroundStyle(.secondary)
                    Segments(
                        label: language.text("Deweathering engine", "去气象引擎"),
                        selection: $model.chemMethod,
                        options: [
                            ("dml", "DML"),
                            ("crossfit", language.text("Cross-fit", "交叉拟合")),
                            ("standard", language.text("Standard", "标准")),
                        ])
                }
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Folds", "折数"),
                        value: $model.chemSplits, range: 0...10)
                    Text(language.text("folds (0 = engine)", "折数（0=引擎）"))
                        .font(.caption).foregroundStyle(.secondary)
                    DecimalField(
                        label: language.text("Cutoff days", "截断天数"),
                        value: $model.chemCutoffDays)
                    Text(language.text("cutoff days (0 = engine)", "截断天数（0=引擎）"))
                        .font(.caption).foregroundStyle(.secondary)
                }
                HStack(spacing: 10) {
                    ToggleChip(
                        text: language.text("Log1p space", "对数空间"),
                        on: model.chemLogTransform
                    ) { model.chemLogTransform.toggle() }
                    ToggleChip(
                        text: language.text("Unpaired", "非配对"),
                        on: model.chemUnpaired,
                        help: language.text(
                            "Use the level series rather than the paired contrast.",
                            "使用水平序列而非配对反差。")
                    ) { model.chemUnpaired.toggle() }
                    ToggleChip(
                        text: language.text("Write pair tables", "写出配对表"),
                        on: model.chemWritePairs,
                        help: language.text(
                            "Save the intermediate Ox/NOx (or precursor) trajectories beside the result.",
                            "在结果旁保存中间 Ox/NOx（或前体物）轨迹。")
                    ) { model.chemWritePairs.toggle() }
                }
            }
        }
    }

    /// The primary tracers whose de-weathered trajectories condition the regime.
    private var precursorTicks: some View {
        FormRow(
            language.text("Precursors", "前体物"),
            help: language.text(
                "Their de-weathered trajectories define the chemical regime the target is conditioned on.",
                "它们去气象化后的轨迹定义了目标物去气象化所依据的化学体制。")
        ) {
            Flow(spacing: 6) {
                ForEach(model.numericColumns, id: \.self) { name in
                    ToggleChip(text: name, on: model.regimePrecursors.contains(name)) {
                        if model.regimePrecursors.contains(name) {
                            model.regimePrecursors.remove(name)
                        } else {
                            model.regimePrecursors.insert(name)
                        }
                    }
                }
            }
        }
    }

    /// Trap 1: thermal variables held fixed for conditional kNN dispersion resampling.
    private var pathConditionalControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            FormRow(
                language.text("Thermal vars", "热力/辐射变量"),
                help: language.text(
                    "Bidirectional thermal/radiative variables held fixed at observed values and used to condition the dispersion kNN pool.",
                    "固定在观测值上并用于条件 kNN 匹配的双向热力/辐射变量（如 t2m、ssrd、rh）。")
            ) {
                Flow(spacing: 6) {
                    ForEach(model.numericColumns, id: \.self) { name in
                        ToggleChip(text: name, on: model.pathThermalVars.contains(name)) {
                            if model.pathThermalVars.contains(name) {
                                model.pathThermalVars.remove(name)
                            } else {
                                model.pathThermalVars.insert(name)
                            }
                        }
                    }
                }
            }
            FormRow(language.text("Conditioning", "条件设置")) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 12) {
                        NumberStepper(
                            label: language.text("kNN k (0=auto)", "近邻 k（0=自动）"),
                            value: $model.pathConditionalK, range: 0...1000, step: 10)
                        ToggleChip(
                            text: language.text("Log-space (log1p)", "对数空间"),
                            on: model.pathLogTransform
                        ) { model.pathLogTransform.toggle() }
                    }
                    HStack(spacing: 12) {
                        ToggleChip(
                            text: language.text(
                                "Decouple smooth T→Y (Estimand C)",
                                "解耦平滑直接热力项（估计量 C）"),
                            on: model.pathDecoupleDirectThermal,
                            help: language.text(
                                "Remove smooth direct thermal/chemical response via RKD while retaining non-smooth kinked heating emissions.",
                                "利用拐点回归扣除平滑直接热力/化学响应，仅保留非光滑供暖排放。")
                        ) { model.pathDecoupleDirectThermal.toggle() }
                        if model.pathDecoupleDirectThermal {
                            TextField(
                                language.text("Base °C (auto)", "基准 °C（自动）"),
                                text: $model.pathHeatingBase
                            )
                            .frame(width: 112)
                            .textFieldStyle(.roundedBorder)
                        }
                    }
                }
            }
        }
    }

    /// Trap 1 & 3: conservative co-emitted tracer selection.
    private var tracerRatioControls: some View {
        FormRow(
            language.text("Tracer ratio", "示踪物比值"),
            help: language.text(
                "Co-emitted conservative primary tracer sharing the same dilution operator (CO, traffic NOx, or Rn-222).",
                "与目标物共享同一扩散算子的共排保守示踪物（如 CO、交通源 NOx 或 Rn-222）。")
        ) {
            VStack(alignment: .leading, spacing: 8) {
                columnMenu(language.text("Tracer", "示踪物"), $model.tracerColumn)
                Segments(
                    label: language.text("Background", "本底"),
                    selection: $model.tracerBgMode,
                    options: [
                        ("quantile", language.text("5% quantile", "5% 分位")),
                        ("rolling_quantile", language.text("Rolling 5%", "滚动 5%")),
                        ("0.0", "0"),
                    ])
            }
        }
    }

    /// Trap 3: SIMEX measurement-error debiasing controls.
    private var simexControls: some View {
        FormRow(
            language.text("SIMEX EIV", "SIMEX 误差设置"),
            help: language.text(
                "Noisy covariate (e.g. ERA5 blh), error SD (relative log-SD under multiplicative mode), and extrapolant curve.",
                "含噪协变量（如 ERA5 blh）、误差标准差（乘性模式下为相对对数标准差）及外推曲线。")
        ) {
            VStack(alignment: .leading, spacing: 8) {
                columnMenu(language.text("Noisy", "含噪列"), $model.simexNoisyVar)
                HStack(spacing: 12) {
                    Text(language.text("Noise SD", "误差 SD"))
                        .foregroundStyle(.secondary)
                    TextField(
                        "0.35",
                        value: $model.simexNoiseSD,
                        format: .number.precision(.fractionLength(2))
                    )
                    .frame(width: 68)
                    .textFieldStyle(.roundedBorder)
                    NumberStepper(
                        label: language.text("Replicates", "重复数"),
                        value: $model.simexReplicates, range: 2...40, step: 2)
                }
                HStack(spacing: 12) {
                    Text(language.text("Error AR(1) ρ", "误差自相关 ρ"))
                        .foregroundStyle(.secondary)
                    TextField(
                        "0.00",
                        value: $model.simexErrorAutocorr,
                        format: .number.precision(.fractionLength(2))
                    )
                    .frame(width: 68)
                    .textFieldStyle(.roundedBorder)
                    Text(language.text("(0 = iid; e.g. 0.70 synoptic)", "（0=白噪声；如 0.70 天气尺度）"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Segments(
                    label: language.text("Error mode", "误差模型"),
                    selection: $model.simexNoiseMode,
                    options: [
                        ("multiplicative", language.text("Multiplicative", "乘性")),
                        ("additive", language.text("Additive", "加性")),
                    ])
                Segments(
                    label: language.text("Extrapolant", "外推曲线"),
                    selection: $model.simexExtrap,
                    options: [
                        ("quadratic", language.text("Quadratic", "二次")),
                        ("rational", language.text("Rational", "有理函数")),
                        ("linear", language.text("Linear", "线性")),
                    ])
            }
        }
    }

    /// The Chronos zero-shot controls: how the weather is marginalised, the
    /// ICN options, the draw count, the device and the checkpoint to load.
    private var chronosControls: some View {
        VStack(alignment: .leading, spacing: 12) {
            FormRow(language.text("Mode", "模式"), help: chronosModeHelp) {
                Segments(
                    label: language.text("Mode", "模式"), selection: $model.chronosMode,
                    options: [
                        ("deweather", language.text("Zero-shot", "零样本")),
                        ("icn", language.text("In context (ICN)", "上下文内（ICN）")),
                    ])
            }
            if model.chronosMode == "icn" {
                FormRow(
                    language.text("Estimate", "估计"),
                    help: language.text(
                        "Level reports the counterfactual series; paired keeps the observed event by adding the draw-derived weather contrast to the observation.",
                        "Level 给出反事实序列；paired 将抽样得到的气象反差加到观测上，保留原有事件。")
                ) {
                    Segments(
                        label: language.text("Estimate", "估计"),
                        selection: $model.chronosEstimate,
                        options: [
                            ("level", language.text("Level", "水平")),
                            ("paired", language.text("Paired", "配对")),
                        ])
                }
                FormRow(
                    language.text("Pairing", "配对方式"),
                    help: language.text(
                        "How the observed series is re-based onto the counterfactual weather. Auto follows the engine: log-ratio under the log transform, ratio otherwise.",
                        "观测序列如何重新锚定到反事实气象。自动遵循引擎规则：对数变换时为对数比，否则为比值。")
                ) {
                    Picker(
                        language.text("Pairing", "配对方式"), selection: $model.chronosPairing
                    ) {
                        Text(language.text("Auto", "自动")).tag("auto")
                        Text(language.text("Additive", "加性")).tag("additive")
                        Text(language.text("Ratio", "比值")).tag("ratio")
                        Text(language.text("Log ratio", "对数比")).tag("log_ratio")
                        Text(language.text("Rank", "秩")).tag("rank")
                    }
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .fixedSize()
                }
                FormRow(
                    language.text("Point estimate", "点估计"),
                    help: language.text(
                        "The predictive fan's point forecast: its median, or the quantile mean, which removes part of the level bias under multiplicative noise.",
                        "预测分布的点预测：中位数，或分位数均值（可去除乘性噪声下的部分水平偏差）。")
                ) {
                    Segments(
                        label: language.text("Point estimate", "点估计"),
                        selection: $model.chronosPointEstimate,
                        options: [
                            ("median", language.text("Median", "中位数")),
                            ("quantile_mean", language.text("Quantile mean", "分位数均值")),
                        ])
                }
                FormRow(
                    language.text("Options", "选项"),
                    help: language.text(
                        "The log transform runs the pairing in log1p space; the surprise gate down-weights anchor draws whose own error is large.",
                        "对数变换在 log1p 空间做配对；惊喜门控按锚点自身误差降低其抽样权重。")
                ) {
                    VStack(alignment: .leading, spacing: 8) {
                        ToggleChip(
                            text: language.text("Log1p space", "对数空间"),
                            on: model.chronosLogTransform
                        ) { model.chronosLogTransform.toggle() }
                        ToggleChip(
                            text: language.text("Debias residuals", "残差去偏"),
                            on: model.chronosDebiasResidual,
                            help: language.text(
                                "Fit an out-of-fold corrector to the factual residuals and remove its weather contrast from level, paired and factual.",
                                "对事实残差拟合样本外校正器，并从水平、配对与事实序列中去除其气象反差。")
                        ) { model.chronosDebiasResidual.toggle() }
                        HStack(spacing: 8) {
                            ToggleChip(
                                text: language.text("Surprise gate", "惊喜门控"),
                                on: model.chronosGateSurprise
                            ) { model.chronosGateSurprise.toggle() }
                            if model.chronosGateSurprise {
                                DecimalField(
                                    label: language.text("Scale", "尺度"),
                                    value: $model.chronosSurpriseTau)
                                Text("τ")
                                    .font(.callout)
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                }
            }
            FormRow(
                language.text("Draws", "抽样次数"),
                help: language.text(
                    "Each draw is a full forward pass of the checkpoint, so this dominates the run time.",
                    "每次抽样都是一次完整的检查点前向计算，决定主要耗时。")
            ) {
                HStack(spacing: 8) {
                    NumberStepper(
                        label: language.text("Draws", "抽样次数"), value: $model.chronosDraws,
                        range: 1...64)
                    Text(language.text("forward passes", "次前向"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            FormRow(
                language.text("Window", "窗口"),
                help: language.text(
                    "The checkpoint's context and prediction lengths; 0 keeps its own.",
                    "检查点的上下文与预测长度；0 使用其自身值。")
            ) {
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Context", "上下文"),
                        value: $model.chronosContextLength, range: 0...4096, step: 128)
                    Text(language.text("context", "上下文"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    NumberStepper(
                        label: language.text("Prediction", "预测"),
                        value: $model.chronosPredictionLength, range: 0...2048, step: 64)
                    Text(language.text("prediction", "预测"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            FormRow(
                language.text("Interval levels", "区间水平"),
                help: language.text(
                    "Comma-separated quantiles for the deweather outputs; empty keeps the checkpoint's levels.",
                    "去气象化输出用的逗号分隔分位数；留空用检查点自带水平。")
            ) {
                TextField("0.1,0.5,0.9", text: $model.chronosQuantiles)
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(maxWidth: 180)
            }
            if model.chronosMode == "icn" {
                FormRow(
                    language.text("Draw bank", "抽样库"),
                    help: language.text(
                        "Keep the raw ICN draws as a file, or read a stored set back and re-aggregate it on CPU without another model pass.",
                        "把 ICN 原始抽样保存为文件，或读回已有抽样在 CPU 上重新聚合，无需再次前向。")
                ) {
                    VStack(alignment: .leading, spacing: 8) {
                        ToggleChip(
                            text: language.text("Save the raw draws", "保存原始抽样"),
                            on: model.chronosSaveBank,
                            help: language.text(
                                "Writes draw_bank.pkl beside the result; a loaded bank takes precedence.",
                                "在结果旁写出 draw_bank.pkl；已选读回文件时以读回为准。")
                        ) { model.chronosSaveBank.toggle() }
                        HStack(spacing: 8) {
                            FilePickRow(
                                button: language.text("Choose…", "选择…"),
                                path: model.chronosBankPath,
                                placeholder: language.text("A saved draw bank", "已保存的抽样库"),
                                revealLabel: language.text("Show in Finder", "在访达中显示")
                            ) {
                                if let path = chooseFile([.data]) {
                                    model.chronosBankPath = path
                                }
                            }
                            if model.chronosBankPath != nil {
                                Button(language.text("Clear", "清除")) {
                                    model.chronosBankPath = nil
                                }
                            }
                        }
                    }
                }
            }
            FormRow(
                language.text("Device", "设备"),
                help: language.text(
                    "Auto takes CUDA where present, else Apple's MPS, else the CPU.",
                    "自动优先 CUDA，其次 Apple MPS，最后 CPU。")
            ) {
                Segments(
                    label: language.text("Device", "设备"), selection: $model.chronosDevice,
                    options: [
                        ("auto", language.text("Auto", "自动")), ("cpu", "CPU"),
                        ("mps", "MPS"), ("cuda", "CUDA"),
                    ])
            }
            FormRow(
                language.text("Checkpoint", "检查点"),
                help: language.text(
                    "The published Chronos checkpoint, or a saved checkpoint or LoRA adapter directory to load in its place.",
                    "默认使用内置 Chronos 检查点；也可改建或 LoRA 适配器目录。")
            ) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        FilePickRow(
                            button: language.text("Choose…", "选择…"),
                            path: model.chronosModelPath,
                            placeholder: language.text(
                                "Published checkpoint", "内置检查点"),
                            revealLabel: language.text("Show in Finder", "在访达中显示")
                        ) {
                            if let path = chooseFile([.folder]) {
                                model.chronosModelPath = path
                            }
                        }
                        if model.chronosModelPath != nil {
                            Button(language.text("Default", "默认")) {
                                model.chronosModelPath = nil
                            }
                        }
                    }
                    Text(
                        language.text(
                            "The first use downloads about 500 MB of weights.",
                            "首次使用会下载约 500 MB 权重。")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            Rule()
            FormRow(
                language.text("Fine-tune", "微调"),
                help: language.text(
                    "Adapt the checkpoint to this record (needs the finetune extra; LoRA also needs peft). The adapted folder is saved, then used as this page's checkpoint.",
                    "把检查点适配到当前记录（需 finetune 额外依赖，LoRA 还需 peft）。适配目录保存后即用作本页检查点。")
            ) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        Segments(
                            label: language.text("Mode", "模式"),
                            selection: $model.finetuneMode,
                            options: [
                                ("lora", "LoRA"), ("full", language.text("Full", "全量")),
                            ])
                        NumberStepper(
                            label: language.text("Steps", "步数"),
                            value: $model.finetuneSteps, range: 50...10_000, step: 50)
                    }
                    HStack(spacing: 10) {
                        NumberStepper(
                            label: language.text("Batch size", "批大小"),
                            value: $model.finetuneBatchSize, range: 0...256, step: 8)
                        Text(language.text("batch (0 = trainer)", "批（0=训练器）"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        DecimalField(
                            label: language.text("Learning rate", "学习率"),
                            value: $model.finetuneLearningRate)
                        Text(language.text("learning rate (0 = trainer)", "学习率（0=训练器）"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    HStack(spacing: 8) {
                        FilePickRow(
                            button: language.text("Choose…", "选择…"),
                            path: model.finetuneOutput,
                            placeholder: language.text("Output folder", "输出目录"),
                            revealLabel: language.text("Show in Finder", "在访达中显示")
                        ) {
                            if let path = chooseFile([.folder]) {
                                model.finetuneOutput = path
                            }
                        }
                        Button(language.text("Fine-tune", "微调")) {
                            endEditing()
                            Task { await model.runFinetune() }
                        }
                        .disabled(!model.canFinetune)
                    }
                    if let problem = model.finetuneProblem, !model.busy {
                        Text(problem.0)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            Rule()
            FormRow(
                language.text("Save checkpoint", "保存检查点"),
                help: language.text(
                    "Write the page's checkpoint -- the built-in one, or the folder chosen above -- into a folder, so it can be archived or reused without loading the published weights again.",
                    "把本页检查点（内置检查点或上方所选目录）写入一个目录，便于归档或复用，无需再次加载已发布的权重。")
            ) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        FilePickRow(
                            button: language.text("Choose…", "选择…"),
                            path: model.saveEstimatorOutput,
                            placeholder: language.text("Output folder", "输出目录"),
                            revealLabel: language.text("Show in Finder", "在访达中显示")
                        ) {
                            if let path = chooseFile([.folder]) {
                                model.saveEstimatorOutput = path
                            }
                        }
                        Button(language.text("Save", "保存")) {
                            endEditing()
                            Task { await model.runSaveEstimator() }
                        }
                        .disabled(!model.canSaveEstimator)
                    }
                    if let note = model.saveEstimatorNote {
                        Text(note)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                }
            }
        }
    }

    private var chronosModeHelp: String {
        model.chronosMode == "icn"
            ? language.text(
                "Future-only in-context normalisation (ICN-v1): each block's future weather is resampled and the checkpoint's forecast is re-read in context.",
                "仅干预未来的上下文内归一化（ICN-v1）：对每个区块的未来气象重采样，并在上下文中重读检查点预测。")
            : language.text(
                "The checkpoint conditions on past and future weather, which is resampled from the record.",
                "检查点同时以过去和未来的气象为条件，气象取值从记录中重采样。")
    }

    private var dataset: some View {
        FormRow(
            language.text("Resample from", "重采样数据"),
            help: model.poolSource == "custom"
                ? language.text(
                    "The resampled variables take their values from this file, which needs a column for each. Calendar variables can be derived from its date column.",
                    "参与重采样的变量取自该文件，文件需包含对应的列。时间变量可由其 date 列派生。")
                : language.text(
                    "The values come from the table's own record.", "取值来自当前数据表自身的记录。")
        ) {
            VStack(alignment: .leading, spacing: 8) {
                Segments(
                    label: language.text("Resample from", "重采样数据"),
                    selection: $model.poolSource,
                    options: [
                        ("record", language.text("This table", "当前数据")),
                        ("custom", language.text("Custom dataset", "自定义数据集")),
                    ])
                if model.poolSource == "custom" {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"), path: model.poolPath,
                        placeholder: language.text("CSV, Excel or Parquet", "CSV、Excel 或 Parquet"),
                        revealLabel: language.text("Show in Finder", "在访达中显示")
                    ) {
                        if let path = chooseFile(AppModel.poolTypes) {
                            Task { await model.choosePool(path) }
                        }
                    }
                    if let pool = model.poolTable {
                        Text(describe(pool))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    if !model.poolMissing.isEmpty {
                        Notice(
                            language.text("Columns missing from the dataset", "数据集缺少以下列"),
                            message: model.poolMissing.joined(separator: ", "),
                            tone: .warning)
                    }
                    if model.poolNeedsDate {
                        Notice(
                            language.text(
                                "DML needs a date column in the dataset",
                                "DML 要求数据集包含 date 列"),
                            tone: .warning)
                    }
                }
            }
        }
    }

    private func describe(_ pool: TableSummary) -> String {
        var text = language.text(
            "\(pool.rows.formatted()) rows · \(pool.columns.count) columns",
            "\(pool.rows.formatted()) 行 · \(pool.columns.count) 列")
        if let start = pool.start, let end = pool.end {
            text += " · \(start.prefix(10)) – \(end.prefix(10))"
        }
        return text
    }

    @ViewBuilder private var variables: some View {
        if model.resamplesAllTogether {
            FormRow(
                language.text("Resample variables", "重采样变量"),
                help: language.text(
                    "A world model resamples all of its meteorological predictors together.",
                    "世界模型将全部气象预测变量一起重采样。")
            ) {
                Text(model.resampleList.joined(separator: ", "))
                    .font(.callout.monospaced())
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
        } else {
            variableChips
        }
    }

    private var variableChips: some View {
        let names = model.normalisePredictors
        return FormRow(
            language.text("Resample variables", "重采样变量"),
            help: language.text(
                "Ticked variables are averaged over the values the dataset holds; the others keep each timestamp's own value. Resampling a time variable removes its cycle from the series.",
                "勾选的变量在数据集的取值上取平均，其余保持各时刻的原值。对时间变量重采样会从序列中去掉相应的周期。")
        ) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Button(language.text("Covariates only", "仅协变量")) { model.resampleAll(nil) }
                    Button(language.text("All", "全选")) { model.resampleAll(true) }
                    Button(language.text("None", "清空")) { model.resampleAll(false) }
                    Spacer(minLength: 0)
                    Text(
                        language.text(
                            "\(model.resampleList.count) of \(names.count) chosen",
                            "已选 \(model.resampleList.count) / \(names.count)")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
                .controlSize(.small)
                Flow(spacing: 6) {
                    ForEach(names, id: \.self) { name in
                        ToggleChip(
                            text: name, on: model.resamples(name),
                            detail: TimeVariableChips.meaning(of: name, language)
                        ) {
                            model.resampleOverrides[name] = !model.resamples(name)
                        }
                    }
                }
            }
        }
    }

    private var hint: String {
        if model.busy { return language.text("A job is running", "有任务正在运行") }
        if let problem = model.zeroShotProblem { return problem.0 }
        if model.zeroShotEngine {
            return model.resampleList.isEmpty
                ? language.text("Tick a variable to resample", "请至少勾选一个重采样变量") : ""
        }
        if ownModel && !model.canFit {
            return language.text(
                "Complete the settings on Model", "请先在“模型”页完成设置")
        }
        if let problem = model.chemistryProblem { return problem.0 }
        if !ownModel && model.trained == nil {
            return language.text("Train a model on Model", "请先在“模型”页训练模型")
        }
        if model.resampleList.isEmpty {
            return language.text(
                "Tick a variable to resample", "请至少勾选一个重采样变量")
        }
        if model.poolSource == "custom" {
            if model.poolTable == nil {
                return language.text("Choose the dataset", "请选择数据集")
            }
            if !model.poolMissing.isEmpty || model.poolNeedsDate {
                return language.text(
                    "The dataset cannot supply the resampled variables", "数据集无法提供重采样所需数据")
            }
        }
        return ""
    }
}

// MARK: - Chronos backtest

/// The checkpoint's own verification: a rolling forecast of the record, scored
/// as a distribution — CRPS, PIT and interval coverage, by forecast lead. The
/// closest thing to a held-out set a zero-shot model has here.
struct ChronosBacktestCard: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Card(
            language.text("Probabilistic backtest", "概率回测"),
            subtitle: language.text(
                "Roll the checkpoint over the record and score its quantiles against what happened.",
                "让检查点在记录上滚动预测，并按分位数与实际值评分。")
        ) {
            HStack(spacing: 8) {
                NumberStepper(
                    label: language.text("Horizon", "步长"),
                    value: $model.backtestHorizon, range: 0...720, step: 1)
                NumberStepper(
                    label: language.text("Stride", "间隔"),
                    value: $model.backtestStride, range: 0...720, step: 1)
                Text(language.text("0 uses the checkpoint's own", "0 表示使用检查点默认值"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: 10) {
                ToggleChip(
                    text: language.text("Calibrate on the earlier half", "在前半段校准"),
                    on: model.backtestCalibrate
                ) { model.backtestCalibrate.toggle() }
                if model.backtestCalibrate {
                    DecimalField(
                        label: language.text("Calibration share", "校准比例"),
                        value: $model.backtestCalibrationFrac)
                }
                ToggleChip(
                    text: language.text("Write the per-anchor forecasts", "写出逐锚点预测"),
                    on: model.backtestPredictions,
                    help: language.text(
                        "Also writes backtest_predictions.csv: every anchor's forecast beside the observation.",
                        "同时写出 backtest_predictions.csv：每个锚点的预测与观测。")
                ) { model.backtestPredictions.toggle() }
                Spacer(minLength: 0)
                Button {
                    endEditing()
                    Task { await model.runBacktest() }
                } label: {
                    Label(language.text("Backtest", "回测"), systemImage: "checklist")
                }
                .disabled(!model.canBacktest)
            }
            if !model.backtestSummary.isEmpty {
                MonoBlock(text: model.backtestSummary)
            }
            if let payload = model.backtestByLead {
                BacktestCoverageChart(payload: payload)
                HStack(spacing: 8) {
                    PathChip(
                        path: payload.path,
                        revealLabel: language.text("Show in Finder", "在访达中显示"))
                    Text(language.text("coverage by lead", "按步长的覆盖率"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else {
                Text(
                    language.text(
                        "Scores the checkpoint, not the normalisation; reports CRPS, the PIT KS statistic and the 50/80/90 % intervals' coverage.",
                        "评价检查点本身而非归一化结果；报告 CRPS、PIT KS 统计量以及 50/80/90% 区间的覆盖率。")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            if let calibration = model.backtestCalibration {
                CalibrationChart(payload: calibration)
                HStack(spacing: 8) {
                    PathChip(
                        path: calibration.path,
                        revealLabel: language.text("Show in Finder", "在访达中显示"))
                    Text(
                        language.text(
                            "reliability: mean forecast against mean outcome, whisker p10-p90 · worst |bias| \(String(format: "%.2f", calibration.biasMax))",
                            "可靠性：平均预测对平均观测，须线为 p10–p90 · 最大 |偏差| \(String(format: "%.2f", calibration.biasMax))"
                        )
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
        }
    }
}

/// The share of outcomes that fell inside the 80 % interval at each forecast
/// lead, against the nominal 0.8.
struct BacktestCoverageChart: View {
    let payload: SeriesPayload

    private struct Point: Identifiable {
        var id: Double { lead }
        var lead: Double
        var coverage: Double
    }

    private var points: [Point] {
        let lead = payload.columns["lead"] ?? []
        let coverage = payload.columns["coverage_80"] ?? []
        var out: [Point] = []
        for (index, value) in lead.enumerated() {
            guard index < coverage.count, let x = value, let y = coverage[index] else { continue }
            out.append(Point(lead: x, coverage: y))
        }
        return out
    }

    var body: some View {
        let points = self.points
        Chart {
            RuleMark(y: .value("nominal", 0.8))
                .foregroundStyle(Theme.baseline)
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(points) { point in
                LineMark(
                    x: .value("lead", point.lead),
                    y: .value("coverage", point.coverage)
                )
                .foregroundStyle(Theme.series1)
                .lineStyle(StrokeStyle(lineWidth: 1.6, lineJoin: .round))
            }
        }
        .chartXAxisLabel(position: .bottom, alignment: .center) {
            Text("lead").font(.caption2).foregroundStyle(Theme.mutedText)
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.gridline)
                AxisValueLabel().font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .frame(minHeight: 180)
        .accessibilityLabel("coverage of the 80 percent interval by lead")
    }
}

/// The reliability curve: each bin's mean forecast against its observed mean,
/// with the observations' 10-90 % spread and the perfect-calibration diagonal.
/// Points below the diagonal mean the forecast ran hot.
struct CalibrationChart: View {
    let payload: CalibrationPayload

    private var bounds: (low: Double, high: Double) {
        let values = payload.points.flatMap { [$0.x, $0.y, $0.low, $0.high] }
        guard let low = values.min(), let high = values.max() else { return (0, 1) }
        return low == high ? (low - 1, high + 1) : (low, high)
    }

    var body: some View {
        let bounds = self.bounds
        Chart {
            LineMark(
                x: .value("prediction", bounds.low),
                y: .value("observation", bounds.low)
            )
            .foregroundStyle(by: .value("series", "identity"))
            .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            LineMark(
                x: .value("prediction", bounds.high),
                y: .value("observation", bounds.high)
            )
            .foregroundStyle(by: .value("series", "identity"))
            .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(payload.points) { point in
                BarMark(
                    x: .value("prediction", point.x),
                    yStart: .value("p10", point.low),
                    yEnd: .value("p90", point.high),
                    width: .fixed(2)
                )
                .foregroundStyle(Theme.series1.opacity(0.4))
                LineMark(
                    x: .value("prediction", point.x),
                    y: .value("observation", point.y)
                )
                .foregroundStyle(by: .value("series", "reliability"))
                .lineStyle(StrokeStyle(lineWidth: 1.6, lineJoin: .round))
                PointMark(
                    x: .value("prediction", point.x),
                    y: .value("observation", point.y)
                )
                .foregroundStyle(Theme.series1)
                .symbolSize(36)
            }
        }
        .chartForegroundStyleScale(["identity": Theme.baseline, "reliability": Theme.series1])
        .chartLegend(.hidden)
        .chartXAxisLabel(position: .bottom, alignment: .center) {
            Text("mean forecast").font(.caption2).foregroundStyle(Theme.mutedText)
        }
        .chartYAxisLabel(position: .leading, alignment: .center) {
            Text("mean outcome").font(.caption2).foregroundStyle(Theme.mutedText)
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 4)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.gridline)
                AxisValueLabel().font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.gridline)
                AxisValueLabel().font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .frame(minHeight: 180)
        .accessibilityLabel("reliability of the forecast quantiles")
    }
}

// MARK: - Decompose

struct DecomposePanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if model.table == nil {
                NeedsTableCard(model: model)
            } else {
                setup
                if let series = model.decompositionSeries {
                    SeriesCard(
                        title: language.text("Components", "分解结果"),
                        payload: series,
                        names: series.drawable(
                            ["observed", "emi_total", "emi_base", "met_total", "met_base"]),
                        language: language)
                    if let components = model.decompositionComponents {
                        ComponentCards(model: model, payload: components)
                    }
                    ReadingCard(
                        title: language.text("The engine's reading", "引擎的解读"),
                        text: model.decompositionReading, language: language)
                    if let interactions = model.decompositionInteractions {
                        Card(
                            language.text("Pairwise interactions", "两两交互"),
                            subtitle: language.text(
                                "Main effects and pairwise Grabisch–Roubens indices: each pair's joint effect beyond its two parts.",
                                "主效应与两两 Grabisch–Roubens 指数：每对变量超出各自单独效应的联合作用。")
                        ) {
                            PreviewGrid(
                                columns: interactions.columns, rows: interactions.preview, language: language)
                        } accessory: {
                            Button {
                                revealInFinder(interactions.source)
                            } label: {
                                Image(systemName: "folder")
                            }
                            .buttonStyle(.borderless)
                            .help(
                                language.text(
                                    "Show the interactions table in Finder", "在访达中显示交互表"))
                        }
                        ReadingCard(
                            title: language.text(
                                "The interaction reading", "交互解读"),
                            text: model.decompositionInteractionsReading, language: language)
                    }
                } else {
                    EmptyCard(
                        language.text("No decomposition yet", "还没有分解结果"),
                        symbol: Panel.decompose.symbol,
                        message: language.text(
                            "The step fits its own model on the table with the target and covariates chosen on Model.",
                            "该步骤使用“模型”页选定的目标与协变量，在表格上单独拟合模型。"))
                }
            }
        }
    }

    private var setup: some View {
        Card(
            language.text("Decompose", "因子分解"),
            subtitle: language.text(
                "Split the target into the part each group of variables explains.",
                "将目标列拆分为各组变量分别解释的部分。")
        ) {
            FormRow(language.text("Method", "方法"), help: methodHelp) {
                Segments(
                    label: language.text("Method", "方法"), selection: $model.decomposeMethod,
                    options: [
                        ("emission", language.text("Emission", "排放")),
                        ("meteorology", language.text("Meteorology", "气象")),
                    ])
            }
            if model.decomposeMethod == "meteorology" {
                FormRow(
                    language.text("Engine", "引擎"),
                    help: language.text(
                        "The Model page's backend fits its own model; Chronos attributes in context, with nothing trained and the checkpoint conditioning on the meteorology.",
                        "“模型”页的后端会自行拟合；Chronos 在上下文中归因，无需训练，由检查点以气象为条件。")
                ) {
                    Segments(
                        label: language.text("Engine", "引擎"),
                        selection: $model.decomposeEngine,
                        options: [
                            (
                                "automl",
                                model.usesWorldModel
                                    ? language.text("World model", "世界模型")
                                    : language.text("AutoML", "AutoML")
                            ),
                            ("chronos", language.text("Chronos ICN", "Chronos ICN")),
                        ])
                }
            }
            if model.decomposeChronos {
                FormRow(
                    language.text("Estimate", "估计"),
                    help: language.text(
                        "Level reports the counterfactual split; paired keeps the observed event by adding the draw-derived weather contrast to the observation.",
                        "Level 给出反事实拆分；paired 将抽样得到的气象反差加到观测上，保留原有事件。")
                ) {
                    Segments(
                        label: language.text("Estimate", "估计"),
                        selection: $model.decomposeEstimate,
                        options: [
                            ("level", language.text("Level", "水平")),
                            ("paired", language.text("Paired", "配对")),
                        ])
                }
            }
            if model.decomposeNamesPlayers {
                FormRow(
                    language.text("Attribution", "归因方式"), help: attributionHelp
                ) {
                    Segments(
                        label: language.text("Attribution", "归因方式"),
                        selection: $model.decomposeAttribution,
                        options: [
                            ("auto", language.text("Auto", "自动")),
                            ("sequential", language.text("Sequential", "顺序")),
                            ("shapley", language.text("Shapley", "Shapley")),
                        ])
                }
                FormRow(language.text("Groups", "变量分组"), help: groupsHelp) {
                    HStack(spacing: 8) {
                        TextField(
                            "Wind=ws,u10; Thermo=t2m,rh2m", text: $model.decomposeGroups
                        )
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 360)
                        Button(language.text("Suggest groups", "建议分组")) {
                            model.suggestDecomposeGroups()
                        }
                        Button(language.text("Each alone", "各自单独")) {
                            model.decomposeGroups = ""
                        }
                    }
                }
                FormRow(
                    language.text("Pairwise interactions", "两两交互"), help: interactionsHelp
                ) {
                    ToggleChip(
                        text: language.text("Pairwise interactions", "两两交互"),
                        on: model.decomposeInteractions
                    ) {
                        model.decomposeInteractions.toggle()
                    }
                }
            }
            ValueRow(
                label: language.text("Target", "目标"),
                value: model.target.isEmpty ? "—" : model.target, mono: true)
            ValueRow(
                label: language.text("Covariates", "协变量"),
                value: model.covariateList.isEmpty
                    ? "—" : model.covariateList.joined(separator: ", "),
                mono: true)
            if model.usesWorldModel {
                ValueRow(
                    label: language.text("Time variables", "时间变量"),
                    value: language.text("Built into the world model", "由世界模型自行构造"))
            } else if model.decomposeChronos {
                ValueRow(
                    label: language.text("Time variables", "时间变量"),
                    value: language.text(
                        "Built into the in-context design", "由上下文内设计自行构造"))
            } else {
                ValueRow(
                    label: language.text("Time variables", "时间变量"),
                    value: model.timeList.isEmpty ? "—" : model.timeList.joined(separator: ", "),
                    mono: true)
            }
            if model.decomposeChronos {
                ValueRow(
                    label: language.text("Training", "训练"),
                    value: language.text(
                        "Nothing is trained: the Chronos checkpoint attributes in context",
                        "无需训练：由 Chronos 检查点在上下文中归因"))
                FormRow(
                    language.text("Device", "设备"),
                    help: language.text(
                        "Auto takes CUDA where present, else Apple's MPS, else the CPU.",
                        "自动优先 CUDA，其次 Apple MPS，最后 CPU。")
                ) {
                    Segments(
                        label: language.text("Device", "设备"),
                        selection: $model.chronosDevice,
                        options: [
                            ("auto", language.text("Auto", "自动")), ("cpu", "CPU"),
                            ("mps", "MPS"), ("cuda", "CUDA"),
                        ])
                }
                FormRow(
                    language.text("Checkpoint", "检查点"),
                    help: language.text(
                        "The published Chronos checkpoint, or a saved checkpoint or LoRA adapter directory.",
                        "默认使用内置 Chronos 检查点；也可改建或 LoRA 适配器目录。")
                ) {
                    HStack(spacing: 8) {
                        FilePickRow(
                            button: language.text("Choose…", "选择…"),
                            path: model.chronosModelPath,
                            placeholder: language.text(
                                "Published checkpoint", "内置检查点"),
                            revealLabel: language.text("Show in Finder", "在访达中显示")
                        ) {
                            if let path = chooseFile([.folder]) {
                                model.chronosModelPath = path
                            }
                        }
                        if model.chronosModelPath != nil {
                            Button(language.text("Default", "默认")) {
                                model.chronosModelPath = nil
                            }
                        }
                    }
                }
            } else {
                ValueRow(
                    label: language.text("Training", "训练"),
                    value: model.fitSettings.summary(language))
            }
            if model.decompositionDraws {
                FormRow(language.text("Resample draws", "重采样次数")) {
                    SamplesStepper(model: model)
                }
            }
            Rule()
            ActionRow(
                title: language.text("Decompose", "开始分解"),
                hint: hint, running: model.busy,
                disabled: !model.canDecompose
            ) {
                endEditing()
                Task { await model.runDecompose() }
            }
        }
    }

    private var hint: String {
        if model.busy { return language.text("A job is running", "有任务正在运行") }
        if model.target.isEmpty {
            return language.text("Choose a target on Model", "请在“模型”页选择目标列")
        }
        if model.covariateList.isEmpty {
            return language.text("Choose covariates on Model", "请在“模型”页选择协变量")
        }
        if model.trainingProblem != nil && !model.decomposeChronos {
            return language.text(
                "Correct the training settings on Model", "请在“模型”页修正训练参数")
        }
        if model.decomposeMethod == "emission" && !model.usesWorldModel
            && model.timeList.isEmpty
        {
            return language.text("Tick a time variable on Model", "请在“模型”页勾选时间变量")
        }
        if let problem = model.decomposeGroupsProblem { return problem }
        return ""
    }

    private var attributionHelp: String {
        language.text(
            "Sequential fixes the players one at a time and the split depends on their order. "
                + "Shapley averages each player's effect over every order: 2^k normalisations, "
                + "exact for at most 10 players. Auto uses Shapley when the group field names "
                + "any, else sequential.",
            "顺序法逐个固定参与者，拆分结果依赖顺序。Shapley 对每种顺序平均每个参与者的效应："
                + "2^k 次归一化，最多 10 个玩家时精确。自动：分组栏非空时用 Shapley，否则用顺序法。")
    }

    private var groupsHelp: String {
        language.text(
            "name=column,column; groups separated by semicolons. A covariate in no group is a "
                + "contribution of its own; list every ticked covariate at most once.",
            "名称=列,列；组之间用分号分隔。未列入任何组的协变量单独成项；每个已勾选协变量最多出现一次。")
    }

    private var interactionsHelp: String {
        language.text(
            "Also splits each player's share into a main effect and pairwise Grabisch–Roubens "
                + "interactions with every other player, from the exact Shapley run: no extra fits.",
            "同时把每个参与者的份额拆成主效应和与其他参与者的两两 Grabisch–Roubens 交互，"
                + "复用精确 Shapley 的拟合，不增加计算。")
    }

    private var methodHelp: String {
        switch (model.decomposeMethod, model.usesWorldModel) {
        case ("emission", false):
            language.text(
                "Attributes the signal to one calendar component for each time variable ticked on Model.",
                "按“模型”页勾选的时间变量，将信号归因到对应的时间成分。")
        case ("emission", true):
            language.text(
                "Splits the normalised series into the world model's trend, annual, weekly and diurnal components. On a record shorter than a year, read trend and annual together.",
                "将归一化序列拆分为世界模型的长期趋势、年周期、周变化和日变化。记录不足一年时，趋势与年周期应合并解读。")
        default:
            model.decomposeChronos
                ? language.text(
                    "Attributes the meteorological response in context: future-only weather draws re-read by the Chronos checkpoint, with nothing trained.",
                    "在上下文中归因气象响应：仅干预未来的气象抽样由 Chronos 检查点重读，无需训练。")
                : language.text(
                    "Attributes the signal to each meteorological variable.", "将信号归因到各个气象变量。")
        }
    }
}

// MARK: - Trend

struct TrendPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if let series = model.series {
                Card(
                    language.text("Trend test", "趋势检验"),
                    subtitle: language.text(
                        "Theil–Sen slope with Mann–Kendall; a block bootstrap when the residuals are autocorrelated.",
                        "Theil–Sen 斜率与 Mann–Kendall 检验；残差自相关时附加分块自助法。")
                ) {
                    FormRow(language.text("Column", "列")) {
                        Picker(language.text("Column", "列"), selection: $model.seriesColumn) {
                            ForEach(series.columns.keys.sorted(), id: \.self) { Text($0).tag($0) }
                            if model.hasLongTermSeries {
                                Text(language.text("Long-term (separated)", "长期项（分离）"))
                                    .tag("long-term")
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: 260)
                    }
                    ValueRow(
                        label: language.text("File", "文件"),
                        value: (series.path as NSString).lastPathComponent, mono: true)
                    Rule()
                    FormRow(
                        language.text("Seasonal period", "季节周期"),
                        help: language.text(
                            "Sen's seasonal test pairs by calendar slot (hour 14 with hour 14). Auto reads the record's step; 24, 7 and 12 are options for hourly, daily and monthly records.",
                            "Sen 季节检验按日历时段配对（14 时与 14 时）。自动会从记录步长判断；24、7、12 分别适用于逐时、逐日、逐月记录。")
                    ) {
                        Picker(
                            language.text("Seasonal period", "季节周期"),
                            selection: $model.trendSeasonal
                        ) {
                            Text(language.text("Auto", "自动")).tag("auto")
                            Text(language.text("None", "无")).tag("none")
                            Text("24").tag("24")
                            Text("7").tag("7")
                            Text("12").tag("12")
                        }
                        .labelsHidden()
                        .frame(maxWidth: 160)
                    }
                    FormRow(language.text("Segments", "分段")) {
                        NumberStepper(
                            label: language.text("Segments", "分段"),
                            value: $model.trendSegments, range: 1...4)
                        Text(
                            language.text(
                                "2 or more runs a segmented fit: where the trend breaks, if it does",
                                "2 及以上运行分段拟合：趋势在哪里发生断点")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    FormRow(language.text("Bootstrap replicates", "自助重复次数")) {
                        NumberStepper(
                            label: language.text("Bootstrap replicates", "自助重复次数"),
                            value: $model.trendBootstrap, range: 100...20000, step: 100)
                    }
                    FormRow(language.text("Aggregation", "聚合")) {
                        Segments(
                            label: language.text("Aggregation", "聚合"),
                            selection: $model.trendAggregate,
                            options: [
                                ("none", language.text("None", "无")),
                                ("monthly", language.text("Monthly", "月均")),
                            ])
                        Text(
                            language.text(
                                "Monthly means are the scale a 12-point block bootstrap is written for",
                                "月均是 12 点分块自助法对应的尺度")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    FormRow(language.text("Bootstrap scheme", "自助方案")) {
                        Segments(
                            label: language.text("Bootstrap scheme", "自助方案"),
                            selection: $model.trendScheme,
                            options: [
                                ("moving", language.text("Moving blocks", "移动块")),
                                ("residual", language.text("Residuals", "残差")),
                            ])
                    }
                    FormRow(language.text("Replicate slope", "重复斜率")) {
                        Segments(
                            label: language.text("Replicate slope", "重复斜率"),
                            selection: $model.trendEstimator,
                            options: [
                                ("ols", "OLS"),
                                ("theil-sen", "Theil–Sen"),
                            ])
                    }
                    FormRow(language.text("Block length", "块长")) {
                        NumberStepper(
                            label: language.text("Block length", "块长"),
                            value: $model.trendBlock, range: 0...1000)
                        Text(
                            model.trendBlock == 0
                                ? language.text("auto", "自动")
                                : language.text("points", "点")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    FormRow(
                        language.text("Seed", "种子"),
                        help: language.text(
                            "The bootstrap's random seed; zero keeps the engine's own. The segmented fit uses it too.",
                            "自助法的随机种子；零表示沿用引擎默认。分段拟合也使用它。")
                    ) {
                        NumberStepper(
                            label: language.text("Seed", "种子"),
                            value: $model.trendSeed, range: 0...1_000_000, step: 1)
                        Text(
                            model.trendSeed == 0
                                ? language.text("engine default", "引擎默认")
                                : language.text("seed", "种子")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    Rule()
                    ActionRow(
                        title: model.trendSegments > 1
                            ? language.text("Find trend breaks", "查找趋势断点")
                            : language.text("Run the trend test", "运行趋势检验"),
                        symbol: "chart.line.uptrend.xyaxis",
                        disabled: model.busy
                    ) {
                        Task { await model.runTrend() }
                    }
                }
                .onAppear { model.ensureSeriesColumn() }
                if let numbers = model.trendResult {
                    result(numbers)
                }
                if !model.trendBreaks.isEmpty {
                    breaks
                }
                ReadingCard(
                    title: language.text("Full result", "完整结果"),
                    text: model.trendText, language: language)
            } else {
                NeedsSeriesCard(model: model)
            }
        }
    }

    private func result(_ numbers: TrendNumbers) -> some View {
        Card(
            language.text("Result", "结果"),
            subtitle: numbers.column
        ) {
            TileGrid(minimum: 170) {
                StatTile(
                    label: language.text("Slope per year", "年斜率"),
                    value: format(numbers.slopePerYear),
                    detail: "Theil–Sen")
                StatTile(
                    label: language.text("p-value", "p 值"),
                    value: format(numbers.pValue),
                    detail: "Mann–Kendall")
                StatTile(
                    label: language.text("95 % interval per year", "年斜率 95% 区间"),
                    value: numbers.low.flatMap { low in
                        numbers.high.map { "\(format(low)) … \(format($0))" }
                    } ?? "—",
                    detail: numbers.bootstrapped
                        ? language.text("Block bootstrap", "分块自助法") : "Theil–Sen")
                StatTile(
                    label: language.text("Autocorrelated residuals", "残差自相关"),
                    value: numbers.autocorrelated
                        ? language.text("Yes", "是") : language.text("No", "否"))
            }
        }
    }

    /// The segmented fit: one row per regime, and whether a break was claimed.
    private var breaks: some View {
        Card(
            language.text("Segments", "分段结果"),
            subtitle: model.trendBreaksSignificant
                ? language.text(
                    "\(model.trendBreaks.count) regimes · break at \(String(model.trendBreakAt.prefix(10)))",
                    "\(model.trendBreaks.count) 个阶段 · 断点 \(String(model.trendBreakAt.prefix(10)))")
                : language.text(
                    "No break claimed: the record is one regime", "未判定断点：整段视为一个阶段")
        ) {
            if let p = model.trendBreaksP {
                ValueRow(
                    label: language.text("p of the searched split", "搜索断点的 p 值"),
                    value: String(format: "%.4g", p), mono: true)
            }
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 5) {
                GridRow {
                    ForEach(
                        [
                            language.text("Segment", "阶段"),
                            language.text("Years per year", "年斜率"),
                            language.text("95 % interval", "95% 区间"),
                        ], id: \.self
                    ) { name in
                        Text(name)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Theme.mutedText)
                            .gridColumnAlignment(.trailing)
                    }
                }
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(model.trendBreaks) { segment in
                    GridRow {
                        Text(segment.text).font(.callout.monospaced())
                        Text(segment.slopePerYear.map { String(format: "%.4g", $0) } ?? "—")
                            .font(.callout.monospacedDigit())
                        Text(
                            String(
                                format: "%.4g … %.4g", segment.ciLow, segment.ciHigh)
                        )
                        .font(.callout.monospacedDigit())
                        .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .well()
        }
    }

    private func format(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%.4g", value)
    }
}

// MARK: - Events

struct EventsPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Anomalous episodes", "异常时段"),
                subtitle: language.text(
                    "Flag episodes in the normalised series; written to events.csv.",
                    "在归一化序列上标记异常时段，写入 events.csv。")
            ) {
                if let series = model.series {
                    FormRow(language.text("Column", "列")) {
                        Picker(language.text("Column", "列"), selection: $model.seriesColumn) {
                            ForEach(series.columns.keys.sorted(), id: \.self) { Text($0).tag($0) }
                            if model.hasLongTermSeries {
                                Text(language.text("Long-term (separated)", "长期项（分离）"))
                                    .tag("long-term")
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: 260)
                    }
                }
                FormRow(language.text("Method", "方法")) {
                    Picker(language.text("Method", "方法"), selection: $model.eventsMethod) {
                        Text("IQR").tag("iqr")
                        Text(language.text("Isolation forest", "孤立森林")).tag("isolation")
                        Text(language.text("STL residual", "STL 残差")).tag("stl_residual")
                        Text("Chronos").tag("chronos")
                        Text("JEPA").tag("jepa")
                    }
                    .labelsHidden()
                    .frame(maxWidth: 260)
                }
                Text(methodHelp)
                    .font(.caption)
                    .foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
                Rule()
                if model.eventsMethod == "chronos" {
                    FormRow(language.text("Tail level", "尾部水平")) {
                        DecimalField(
                            label: language.text("Tail level", "尾部水平"), value: $model.eventsAlpha)
                        Text(language.text("two-sided", "双侧"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    FormRow(language.text("Covariates", "协变量")) {
                        Text(
                            model.covariateList.isEmpty
                                ? language.text(
                                    "None: the forecast is unconditional", "无：预测为无条件")
                                : model.covariateList.joined(separator: ", ")
                        )
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                    }
                    FormRow(language.text("Direction", "方向")) {
                        Segments(
                            label: language.text("Direction", "方向"),
                            selection: $model.eventsDirection,
                            options: [
                                ("both", language.text("Both", "双侧")),
                                ("high", language.text("High", "偏高")),
                                ("low", language.text("Low", "偏低")),
                            ])
                    }
                    FormRow(
                        language.text("Window", "窗口"),
                        help: language.text(
                            "Context and forecast lengths in hours; 0 uses the Chronos card's setting.",
                            "以小时计的历史与预测长度；0 表示沿用 Chronos 卡片的设置。")
                    ) {
                        HStack(spacing: 14) {
                            Text(language.text("Context", "历史")).font(.caption)
                                .foregroundStyle(.secondary)
                            NumberStepper(
                                label: language.text("Context length", "历史长度"),
                                value: $model.eventsContextLength, range: 0...8192, step: 128)
                            Text(language.text("Forecast", "预测")).font(.caption)
                                .foregroundStyle(.secondary)
                            NumberStepper(
                                label: language.text("Prediction length", "预测长度"),
                                value: $model.eventsPredictionLength, range: 0...2048, step: 24)
                        }
                    }
                    FormRow(
                        language.text("Conformal", "保形校正"),
                        help: language.text(
                            "Adaptive Conformal Inference widens the interval as the record drifts, so a regime change does not flag every hour.",
                            "自适应保形推断会随记录漂移放宽区间，避免体制变化后每小时都被标记。")
                    ) {
                        ToggleChip(
                            text: "--adaptive", on: model.eventsAdaptive,
                            help: language.text(
                                "Enable causal adaptive conformal inference",
                                "启用因果自适应保形推断")
                        ) {
                            model.eventsAdaptive.toggle()
                        }
                    }
                } else if model.eventsMethod == "jepa" {
                    FormRow(language.text("Covariates", "协变量")) {
                        Text(
                            model.covariateList.isEmpty
                                ? language.text(
                                    "None: tick the weather on the Model page",
                                    "无：请在“模型”页勾选气象变量")
                                : model.covariateList.joined(separator: ", ")
                        )
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                    }
                    FormRow(language.text("Threshold k", "阈值 k")) {
                        DecimalField(
                            label: language.text("Threshold k", "阈值 k"), value: $model.eventsK)
                        Text(
                            language.text(
                                "z-score of the latent innovation",
                                "潜空间新息的 z 分数")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                } else {
                    FormRow(language.text("Threshold k", "阈值 k")) {
                        DecimalField(
                            label: language.text("Threshold k", "阈值 k"), value: $model.eventsK)
                        Text(
                            language.text(
                                "median ± k × the method's spread",
                                "中位数 ± k × 该方法的离散度")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                }
                FormRow(language.text("Minimum length", "最短长度")) {
                    NumberStepper(
                        label: language.text("Minimum length", "最短长度"),
                        value: $model.eventsMinLength, range: 1...168)
                    Text(language.text("rows", "行"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                ValueRow(
                    label: language.text("Input", "输入"),
                    value: (model.eventsMethod == "jepa" ? model.tablePath : model.normalisedPath)
                        .map { ($0 as NSString).lastPathComponent } ?? "—",
                    mono: true)
                Rule()
                ActionRow(
                    title: language.text("Find events", "查找事件"),
                    symbol: "exclamationmark.magnifyingglass",
                    hint: model.eventsMethod == "jepa"
                        ? (jepaInputReady
                            ? ""
                            : language.text(
                                "Open a table and tick a target and weather covariates first",
                                "请先打开表格，并在“模型”页选择目标和气象协变量"))
                        : (model.normalisedPath == nil
                            ? language.text(
                                "Normalise or open a result CSV first",
                                "请先运行归一化或打开结果 CSV")
                            : ""),
                    running: model.busy,
                    disabled: !(model.eventsMethod == "jepa"
                        ? jepaInputReady : model.normalisedPath != nil) || model.busy
                ) {
                    Task { await model.runEvents() }
                }
            }
            if let events = model.eventsTable {
                Card(
                    language.text("Episodes", "事件列表"),
                    subtitle: events.rows > events.preview.count
                        ? language.text(
                            "\(events.rows.formatted()) found · first \(events.preview.count) shown",
                            "共 \(events.rows.formatted()) 个，显示前 \(events.preview.count) 个")
                        : language.text(
                            "\(events.rows.formatted()) found", "共 \(events.rows.formatted()) 个")
                ) {
                    if events.preview.isEmpty {
                        Text(language.text("No episode crossed the threshold.", "没有时段超过阈值。"))
                            .foregroundStyle(.secondary)
                    } else {
                        PreviewGrid(columns: events.columns, rows: events.preview, language: language)
                    }
                } accessory: {
                    Button {
                        revealInFinder(events.source)
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.borderless)
                    .help(language.text("Show events.csv in Finder", "在访达中显示 events.csv"))
                }
            } else if model.eventsMethod == "jepa"
                ? model.tablePath == nil : model.normalisedPath == nil
            {
                NeedsSeriesCard(model: model)
            }
            if let scores = model.eventScoreSeries {
                SeriesCard(
                    title: language.text("Score strip", "分数条"),
                    payload: scores,
                    names: scores.columns["threshold"] != nil
                        ? ["score", "threshold"] : ["score"],
                    language: language,
                    context: [],
                    dashed: ["threshold"],
                    detail: language.text(
                        "Per-timestamp anomaly score · the dashed line is the threshold k",
                        "每个时刻的异常分数 · 虚线为阈值 k"))
            }
            ReadingCard(
                title: language.text("The engine's reading", "引擎的解读"),
                text: model.eventsReading, language: language)
        }
    }

    /// JEPA scores the working table against the ticked meteorology; the
    /// normalised series carries no weather.
    private var jepaInputReady: Bool {
        model.tablePath != nil && !model.target.isEmpty && !model.covariateList.isEmpty
    }

    private var methodHelp: String {
        switch model.eventsMethod {
        case "isolation":
            return language.text(
                "A random forest isolates short runs that differ from the rest; k scales the score threshold.",
                "随机森林隔离与整体不同的短时段；k 缩放得分阈值。")
        case "stl_residual":
            return language.text(
                "Removes the seasonal and trend components, then flags rows whose residual exceeds k robust standard deviations.",
                "去除季节与趋势分量，标记残差超过 k 倍稳健标准差的时刻。")
        case "chronos":
            return language.text(
                "Chronos forecasts each hour from the past with the ticked covariates, and flags where the series falls outside the alpha interval — a conditional, not a raw, anomaly.",
                "Chronos 结合所选协变量由过去预测每一小时，序列落在 alpha 区间之外时标记——这是条件异常，而非原始异常。")
        case "jepa":
            return language.text(
                "An action-conditioned latent model of the target and its weather; a row scores high where the meteorology does not explain the outcome. Scored in-sample on the working table, so it needs the table, a target and ticked covariates.",
                "目标与气象的动作条件潜模型；气象解释不了结果的行得分高。在工作表格上做样本内打分，因此需要表格、目标与勾选的气象协变量。")
        default:
            return language.text(
                "Rows farther than k interquartile ranges from the median; the simplest rule, and blind to weather.",
                "距中位数超过 k 倍四分位距的时刻；最简单的规则，不考虑天气。")
        }
    }
}

// MARK: - Steps that read a run archive

/// A run archive is what `train` or `normalise` wrote (`--run-path`): the model and
/// the table it was trained on. Each step below loads it and runs the library call that has no CLI
/// command of its own.
struct RunArchiveCard: View {
    @Bindable var model: AppModel
    let title: String
    let subtitle: String
    let action: String
    var symbol = "play.fill"
    /// Whether the step draws at random, and so takes a number of draws.
    var draws = false
    /// Why the step cannot take the chosen archive; empty when it can.
    var unavailable = ""
    /// Extra rows the step needs, shown with the archive picker.
    var detail: (() -> AnyView)? = nil
    let run: () async -> Void
    @State private var running = false

    var body: some View {
        let language = model.language
        Card(title, subtitle: subtitle) {
            FormRow(language.text("Run archive", "运行档案")) {
                HStack(spacing: 8) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"),
                        path: model.runArchive,
                        placeholder: language.text("run.joblib", "run.joblib"),
                        revealLabel: language.text("Show in Finder", "在访达中显示")
                    ) {
                        if let path = chooseFile([.data]) { model.chooseRun(path) }
                    }
                    if let latest = model.latestRun, latest != model.runArchive {
                        Button {
                            model.chooseRun(latest)
                        } label: {
                            Label(
                                language.text("Use the latest run", "使用最近一次运行"),
                                systemImage: "clock.arrow.circlepath")
                        }
                        .help(latest)
                    }
                }
            }
            if !unavailable.isEmpty {
                Notice(
                    language.text("Not available for this archive", "此运行档案暂不支持"),
                    message: unavailable, tone: .warning)
            } else if draws {
                FormRow(language.text("Resample draws", "重采样次数")) {
                    SamplesStepper(model: model)
                }
            }
            if let detail { detail() }
            Rule()
            ActionRow(
                title: action, symbol: symbol,
                hint: model.runArchive == nil
                    ? language.text(
                        "Choose the archive a training run wrote", "选择训练运行写出的档案")
                    : "",
                running: running,
                disabled: model.runArchive == nil || running || !unavailable.isEmpty
            ) {
                running = true
                endEditing()
                Task {
                    await run()
                    running = false
                }
            }
        }
    }
}

struct RollingPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Windows", "窗口"),
                subtitle: language.text(
                    "Each window is resampled from its own period, so the estimate follows the weather the record had then.",
                    "每个窗口只从自身时段重采样，估计随记录当时的天气变化。")
            ) {
                HStack(spacing: 18) {
                    HStack(spacing: 8) {
                        Text(language.text("Window", "窗口")).foregroundStyle(.secondary)
                        NumberStepper(
                            label: language.text("Window", "窗口"),
                            value: $model.rollingWindowDays, range: 2...365)
                        Text(language.text("days", "天"))
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    HStack(spacing: 8) {
                        Text(language.text("Step", "步长")).foregroundStyle(.secondary)
                        NumberStepper(
                            label: language.text("Step", "步长"),
                            value: $model.rollingStepDays, range: 1...30)
                        Text(language.text("days", "天"))
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                }
            }
            RunArchiveCard(
                model: model,
                title: language.text("Rolling normalisation", "滚动归一化"),
                subtitle: language.text(
                    "The run's model applied window by window, each resampled from its own period.",
                    "用本次运行的模型逐窗口归一化，每个窗口只从自身时段重采样。"),
                action: language.text("Run the rolling normalisation", "运行滚动归一化"),
                detail: {
                    AnyView(
                        VStack(alignment: .leading, spacing: 10) {
                            FormRow(
                                language.text("Resample draws", "重采样次数"),
                                help: language.text(
                                    "How many resampled copies each window's estimate averages over.",
                                    "每个窗口的估计平均了多少个重采样副本。")
                            ) {
                                NumberStepper(
                                    label: language.text("Resample draws", "重采样次数"),
                                    value: $model.rollingSamples, range: 5...1000, step: 5)
                            }
                            FormRow(
                                language.text("Cores", "并行核数"),
                                help: language.text(
                                    "Window fits run in parallel on this many cores; 0 leaves it to the engine.",
                                    "以该核数并行拟合各窗口；0 由引擎决定。")
                            ) {
                                NumberStepper(
                                    label: language.text("Cores", "并行核数"),
                                    value: $model.rollingCores, range: 0...64)
                            }
                        })
                }
            ) {
                await model.runRolling()
            }
            if let series = model.rollingSeries {
                SeriesCard(
                    title: language.text("Rolling mean", "滚动均值"), payload: series,
                    names: series.drawable(["observed", "rolling_mean"], limit: 2),
                    language: language,
                    detail: language.text(
                        "mean of \(series.windowCount) windows",
                        "\(series.windowCount) 个窗口的均值"))
            }
            multiscale
        }
    }

    /// The fast/meso/slow family: differences between rolling widths isolate the
    /// meteorological residual specific to each timescale.
    private var multiscale: some View {
        Card(
            language.text("Multi-scale decomposition", "多尺度分解"),
            subtitle: language.text(
                "Differences Y_fast − Y_meso − Y_slow − Y_∞ isolate the residual specific to each timescale — like wavelet detail coefficients. Needs the normalisation as its full-record baseline.",
                "Y_fast − Y_meso − Y_slow − Y_∞ 的差分把残差定位到各自的时间尺度——类似小波细节系数。需要先有归一化结果作为全记录基线。")
        ) {
            HStack(spacing: 18) {
                scales(language.text("Fast", "快"), $model.multiscaleFastDays)
                scales(language.text("Meso", "中"), $model.multiscaleMesoDays)
                scales(language.text("Slow", "慢"), $model.multiscaleSlowDays)
                HStack(spacing: 8) {
                    Text(language.text("Samples", "样本数")).foregroundStyle(.secondary)
                    NumberStepper(
                        label: language.text("Samples", "样本数"),
                        value: $model.multiscaleSamples, range: 1...2000, step: 10)
                }
                Spacer(minLength: 0)
            }
            Rule()
            ActionRow(
                title: language.text("Decompose the scales", "分解尺度"),
                symbol: "chart.bar.xaxis",
                hint: multiscaleHint,
                running: model.busy,
                disabled: model.runArchive == nil || model.normalisedPath == nil || model.busy
            ) {
                Task { await model.runMultiscale() }
            }
            if let series = model.multiscaleSeries {
                Rule()
                if let dominant = model.multiscaleDominant,
                    let band = model.multiscaleBands.first(where: { $0.key == dominant })
                {
                    Notice(
                        language.text(
                            "Dominant residual timescale: \(bandName(dominant))",
                            "主导残差尺度：\(bandName(dominant))"),
                        message: language.text(
                            "σ = \(String(format: "%.3g", band.sigma)) over the band's residual. The largest band is where the model's weather response is least adequate.",
                            "该带残差 σ = \(String(format: "%.3g", band.sigma))。σ 最大的尺度正是模型天气响应最不足的地方。"),
                        tone: .warning)
                }
                if !model.multiscaleNotes.isEmpty {
                    Text(model.multiscaleNotes.joined(separator: "\n"))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                SeriesCard(
                    title: language.text("Scale family and differences", "尺度族与差分"),
                    payload: series,
                    names: series.drawable(
                        ["Y_fast", "Y_meso", "Y_slow", "Y_inf", "D_fast", "D_meso", "D_slow"]),
                    language: language)
            }
        }
    }

    private func scales(_ label: String, _ value: Binding<Int>) -> some View {
        HStack(spacing: 8) {
            Text(label).foregroundStyle(.secondary)
            NumberStepper(label: label, value: value, range: 1...3650)
            Text(language.text("days", "天")).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func bandName(_ key: String) -> String {
        switch key {
        case "D_fast": language.text("fast (sub-monthly)", "快（月内）")
        case "D_meso": language.text("meso (intra-seasonal)", "中（季内）")
        case "D_slow": language.text("slow (non-stationarity)", "慢（非平稳）")
        default: key
        }
    }

    private var multiscaleHint: String {
        if model.runArchive == nil {
            return language.text("Choose the run archive a training run wrote", "选择训练运行写出的档案")
        }
        if model.normalisedPath == nil {
            return language.text("Normalise first: Y_∞ is the baseline", "请先归一化：Y_∞ 是基线")
        }
        if model.busy { return language.text("A job is running", "有任务正在运行") }
        return ""
    }
}

struct PDPPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            RunArchiveCard(
                model: model,
                title: language.text("Partial dependence", "部分依赖"),
                subtitle: language.text(
                    "What the model predicts as one covariate is moved, the others held as they are.",
                    "其他协变量保持原样时，模型随某一个协变量变化给出的预测。"),
                action: model.pdpKind == "ale"
                    ? language.text("Compute ALE", "计算 ALE")
                    : language.text("Compute partial dependence", "计算部分依赖"),
                detail: {
                    AnyView(
                        VStack(alignment: .leading, spacing: 10) {
                            FormRow(
                                language.text("Variables", "变量"),
                                help: language.text(
                                    "Comma-separated; empty runs every covariate the model was trained on.",
                                    "逗号分隔；留空则对模型训练用到的全部协变量计算。")
                            ) {
                                TextField(
                                    language.text("Every model covariate", "全部模型协变量"),
                                    text: $model.pdpVariables
                                )
                                .textFieldStyle(.roundedBorder)
                                .font(.callout.monospaced())
                                .frame(maxWidth: 320)
                            }
                            FormRow(
                                language.text("Curves", "曲线"),
                                help: language.text(
                                    "Partial dependence moves one covariate and averages over the rows. ALE integrates local changes within quantile bins, so correlated covariates (temperature and boundary-layer height, say) are evaluated on-manifold instead of extrapolated.",
                                    "偏依赖移动单个协变量并在各行上平均；ALE 在分位箱内积分局部变化，"
                                        + "使相关协变量（如温度与边界层高度）在流形内取值而非外推。")
                            ) {
                                Segments(
                                    label: language.text("Curves", "曲线"),
                                    selection: $model.pdpKind,
                                    options: [
                                        ("pdp", language.text("Partial dependence", "偏依赖")),
                                        ("ale", "ALE"),
                                    ])
                            }
                            if model.pdpKind == "ale" {
                                FormRow(language.text("Bins", "分位箱")) {
                                    NumberStepper(
                                        label: language.text("Bins", "分位箱"),
                                        value: $model.pdpBins, range: 5...100, step: 5)
                                }
                            } else {
                                FormRow(language.text("Grid points", "网格点数")) {
                                    NumberStepper(
                                        label: language.text("Grid points", "网格点数"),
                                        value: $model.pdpGridPoints, range: 5...200, step: 5)
                                }
                            }
                        })
                }
            ) {
                await model.runPDP()
            }
            if !model.pdpCurves.isEmpty {
                Card(
                    language.text("Response by variable", "各变量的响应"),
                    subtitle: language.text(
                        "Line: mean prediction. Band: one standard deviation across rows. The panels share one y axis.",
                        "线：平均预测；阴影：各行之间的一个标准差。各图共用同一纵轴。")
                ) {
                    PDPGrid(curves: model.pdpCurves, language: language)
                } accessory: {
                    if let path = model.pdpPath {
                        PathChip(
                            path: path,
                            revealLabel: language.text("Show in Finder", "在访达中显示"))
                    }
                }
            }
            Card(
                language.text("Chronos in-context dependence", "Chronos 上下文内依赖"),
                subtitle: language.text(
                    "The forecast model itself, not a fitted surrogate: the historical context is held fixed and one covariate is moved across its own quantile range at several forecast origins. The band is the model's lower/upper quantile envelope.",
                    "直接读取预测模型本身，而非拟合的替代模型：历史上下文保持固定，在多个预测起点把单个协变量沿其分位区间移动；阴影为模型的上下分位包络。")
            ) {
                FormRow(
                    language.text("Variables", "变量"),
                    help: language.text(
                        "Comma-separated; empty moves every meteorological covariate the model sees.",
                        "逗号分隔；留空则移动模型看到的全部气象协变量。")
                ) {
                    TextField(
                        language.text("Every met covariate", "全部气象协变量"),
                        text: $model.chronosPDPVars
                    )
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(maxWidth: 320)
                }
                FormRow(
                    language.text("Origins, grid, horizon", "起点、网格、步长"),
                    help: language.text(
                        "How many forecast origins to average over, how many grid points each curve has, and the forecast horizon (0 keeps the model's prediction length).",
                        "平均使用的预测起点数、每条曲线的网格点数，以及预测步长（0 沿用模型的预测长度）。")
                ) {
                    HStack(spacing: 8) {
                        tag(language.text("origins", "起点"))
                        NumberStepper(
                            label: language.text("Origins", "起点"),
                            value: $model.chronosPDPAnchors, range: 1...32)
                        tag(language.text("grid", "网格"))
                        NumberStepper(
                            label: language.text("Grid points", "网格点数"),
                            value: $model.chronosPDPGrid, range: 5...100, step: 5)
                        tag(language.text("horizon", "步长"))
                        NumberStepper(
                            label: language.text("Horizon", "步长"),
                            value: $model.chronosPDPHorizon, range: 0...720, step: 6)
                    }
                }
                FormRow(
                    language.text("Range, past only", "区间、仅历史"),
                    help: language.text(
                        "LO,HI quantiles of each covariate's grid, and covariates the forecast never sees.",
                        "每个协变量网格的 LO,HI 分位，以及预测阶段看不到的协变量。")
                ) {
                    HStack(spacing: 8) {
                        TextField("0.01,0.99", text: $model.chronosPDPRange)
                            .textFieldStyle(.roundedBorder)
                            .font(.callout.monospaced())
                            .frame(maxWidth: 110)
                        TextField(
                            language.text("Past-only covariates", "仅历史协变量"),
                            text: $model.chronosPDPPastOnly
                        )
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 220)
                    }
                }
                ActionRow(
                    title: language.text(
                        "Read the in-context dependence", "读取上下文内依赖"),
                    symbol: "chart.xyaxis.line",
                    hint: model.chronosPDPParams() == nil
                        ? language.text(
                            "Open a table and name a target on the Model page",
                            "请先打开表格并在模型页指定目标")
                        : "",
                    running: model.busy,
                    disabled: model.chronosPDPParams() == nil || model.busy
                ) {
                    Task { await model.runChronosPDP() }
                }
                if !model.chronosPDPCurves.isEmpty {
                    TileGrid(minimum: 170) {
                        StatTile(
                            label: language.text("Variables", "变量数"),
                            value: "\(model.chronosPDPVariablesDone.count)")
                        StatTile(
                            label: language.text("Grid points", "网格点"),
                            value: model.chronosPDPRows.formatted())
                        StatTile(
                            label: language.text("Origins", "起点"),
                            value: "\(model.chronosPDPAnchorsUsed)")
                    }
                    PDPGrid(curves: model.chronosPDPCurves, language: language)
                    if let path = model.chronosPDPPath {
                        PathChip(path: path)
                    }
                }
            }
            Card(
                language.text("Chronos attention", "Chronos 注意力"),
                subtitle: language.text(
                    "Where the target's forecast patches look: the share of attention on the target itself, on known-future and past-only covariates, and across the historical context patches. One forward pass, no surrogate.",
                    "目标预测片段把注意力放在哪里：目标自身、已知未来与仅历史协变量，以及历史上下文片段各占多少。一次前向传播，无需替代模型。")
            ) {
                FormRow(
                    language.text("Origin, horizon, layers", "起点、步长、层"),
                    help: language.text(
                        "The forecast origin (empty takes the last horizon rows), the forecast horizon, and 'all', one transformer layer index or comma-separated indices.",
                        "预测起点（留空取最后若干步长行）、预测步长，以及 all、单个 Transformer 层号或逗号分隔的层号。")
                ) {
                    HStack(spacing: 8) {
                        TextField(
                            language.text("Last rows", "最后若干行"),
                            text: $model.attentionAnchor
                        )
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 160)
                        tag(language.text("horizon", "步长"))
                        NumberStepper(
                            label: language.text("Horizon", "步长"),
                            value: $model.attentionHorizon, range: 0...720, step: 6)
                        TextField("all", text: $model.attentionLayers)
                            .textFieldStyle(.roundedBorder)
                            .font(.callout.monospaced())
                            .frame(maxWidth: 90)
                    }
                }
                FormRow(
                    language.text("Past only", "仅历史"),
                    help: language.text(
                        "Comma-separated covariates the forecast never sees.",
                        "逗号分隔、预测阶段看不到的协变量。")
                ) {
                    TextField(
                        language.text("Past-only covariates", "仅历史协变量"),
                        text: $model.attentionPastOnly
                    )
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(maxWidth: 260)
                }
                ActionRow(
                    title: language.text("Read the attention", "读取注意力"),
                    symbol: "eye",
                    hint: model.chronosAttentionParams() == nil
                        ? language.text(
                            "Open a table and name a target on the Model page",
                            "请先打开表格并在模型页指定目标")
                        : "",
                    running: model.busy,
                    disabled: model.chronosAttentionParams() == nil || model.busy
                ) {
                    Task { await model.runChronosAttention() }
                }
                if !model.attentionGroups.isEmpty {
                    TileGrid(minimum: 170) {
                        StatTile(
                            label: language.text("Target self", "目标自身"),
                            value: percent(model.attentionTargetShare))
                        StatTile(
                            label: language.text("Covariates", "协变量"),
                            value: percent(model.attentionCovariateShare))
                        StatTile(
                            label: language.text("Layers", "层数"),
                            value: "\(model.attentionNLayers)")
                        StatTile(
                            label: language.text("Patches", "片段"),
                            value:
                                "\(model.attentionContextPatches)/\(model.attentionOutputPatches)"
                        )
                    }
                    Text(
                        language.text(
                            "Origin \(model.attentionAnchorUsed)",
                            "起点 \(model.attentionAnchorUsed)")
                    )
                    .font(.caption)
                    .foregroundStyle(Theme.mutedText)
                    ForEach(model.attentionGroups.prefix(12)) { group in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 8) {
                                Text(group.variable)
                                    .font(.caption.monospaced())
                                Text(group.role)
                                    .font(.caption)
                                    .foregroundStyle(Theme.mutedText)
                                Spacer(minLength: 0)
                                Text(percent(group.share))
                                    .font(.caption.monospacedDigit())
                            }
                            ShareBar(fraction: group.share)
                        }
                    }
                    if let series = model.attentionTimeSeries {
                        Text(language.text("Attention by context patch", "按上下文片段的注意力"))
                            .font(.caption.weight(.semibold))
                        SeriesChart(
                            payload: series,
                            names: series.drawable(["share"], limit: 1),
                            language: language, context: [])
                    }
                    if let path = model.attentionTimePath {
                        PathChip(path: path)
                    }
                }
            }
        }
    }

    private func percent(_ fraction: Double?) -> String {
        guard let fraction else { return "—" }
        return String(format: "%.1f %%", 100 * fraction)
    }

    private func tag(_ text: String) -> some View {
        Text(text).font(.caption).foregroundStyle(.secondary)
    }
}

struct UncertaintyPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            RunArchiveCard(
                model: model,
                title: language.text("Uncertainty", "不确定性"),
                subtitle: language.text(
                    "How much of the estimate's spread is the resampling, how much the model form, and how much their interaction.",
                    "估计值的不确定性中有多少来自重采样、多少来自模型形式、多少来自两者交互。"),
                action: language.text("Decompose the uncertainty", "分解不确定性"),
                symbol: "square.stack.3d.up", draws: true,
                unavailable: model.uncertaintyUnavailable
                    ? language.text(
                        "Uncertainty compares tree models with one another. Train a LightGBM or FLAML model for it.",
                        "不确定性分析需要在多个树模型之间比较。请改用 LightGBM 或 FLAML 训练模型。")
                    : "",
                detail: {
                    AnyView(
                        VStack(alignment: .leading, spacing: 10) {
                            FormRow(
                                language.text("Ensemble members", "集成成员数"),
                                help: language.text(
                                    "Each member is trained on its own seed, so the members differ in form.",
                                    "每个成员用不同随机种子训练，因此成员之间在模型形式上不同。")
                            ) {
                                NumberStepper(
                                    label: language.text("Ensemble members", "集成成员数"),
                                    value: $model.uncertaintyModels, range: 1...20)
                            }
                            FormRow(language.text("Member backend", "成员后端")) {
                                Segments(
                                    label: language.text("Member backend", "成员后端"),
                                    selection: $model.uncertaintyBackend,
                                    options: [
                                        ("lightgbm", "LightGBM"), ("flaml", "FLAML"),
                                    ])
                            }
                            FormRow(
                                language.text("Resample variables", "重采样变量"),
                                help: language.text(
                                    "Comma-separated covariates the weather draws resample; empty takes every non-calendar covariate, as normalise does.",
                                    "逗号分隔的参与天气重采样的协变量；留空则沿用 normalise 的做法，取全部非日历协变量。")
                            ) {
                                TextField("ws, temp, RH", text: $model.uncertaintyResample)
                                    .textFieldStyle(.roundedBorder)
                                    .frame(maxWidth: 260)
                            }
                            FormRow(
                                language.text("Seed", "种子"),
                                help: language.text(
                                    "Zero keeps the engine's seed; all ensemble members share it so only the model form varies.",
                                    "零表示沿用引擎默认；所有集成成员共享该种子，因此只有模型形式在变化。")
                            ) {
                                NumberStepper(
                                    label: language.text("Seed", "种子"),
                                    value: $model.uncertaintySeed, range: 0...1_000_000)
                                NumberStepper(
                                    label: language.text("Cores", "核数"),
                                    value: $model.uncertaintyCores, range: 0...64)
                                Text(
                                    model.uncertaintyCores == 0
                                        ? language.text("1 core", "1 核")
                                        : language.text("cores", "核")
                                )
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            }
                            FormRow(
                                language.text("Member settings", "成员设置"),
                                help: language.text(
                                    "A JSON object of backend settings for each member, e.g. {\"n_trials\": 6}; empty keeps the engine's short search.",
                                    "每个成员的后端设置 JSON 对象，例如 {\"n_trials\": 6}；留空沿用引擎的短搜索。")
                            ) {
                                TextField("{\"n_trials\": 6}", text: $model.uncertaintyModelConfig)
                                    .textFieldStyle(.roundedBorder)
                                    .font(.callout.monospaced())
                                    .frame(maxWidth: 320)
                            }
                        })
                }
            ) {
                await model.runUncertainty()
            }
            ReadingCard(
                title: language.text("Summary", "汇总"),
                text: model.uncertaintyText, language: language)
        }
    }
}

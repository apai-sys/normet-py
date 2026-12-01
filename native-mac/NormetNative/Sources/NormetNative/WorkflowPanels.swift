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
                    timeVariables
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
                    options: [("lightgbm", "LightGBM"), ("flaml", "FLAML AutoML")])
            }
            Rule()
            if model.backend == "flaml" {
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
}

/// How the series is normalised: the engine, the model behind it, the dataset and
/// the variables resampled, and how often.
struct NormaliseSetupCard: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }
    private var dml: Bool { model.normaliseEngine == "dml" }

    var body: some View {
        Card(
            language.text("Normalisation", "归一化"),
            subtitle: language.text(
                "Resample the chosen variables and average the model's predictions over the draws.",
                "对所选变量重采样，并对模型在各次抽样上的预测取平均。")
        ) {
            FormRow(
                language.text("Method", "方法"),
                help: dml
                    ? language.text(
                        "Double machine learning: each point is predicted by a model that did not see it.",
                        "双重机器学习：每个点由未见过它的模型预测。")
                    : language.text(
                        "The trained model is held fixed and the variables are resampled by Monte Carlo.",
                        "固定已训练的模型，对变量做蒙特卡洛重采样。")
            ) {
                Segments(
                    label: language.text("Method", "方法"), selection: $model.normaliseEngine,
                    options: [
                        ("standard", language.text("Monte Carlo", "蒙特卡洛")),
                        ("dml", language.text("DML (out-of-fold)", "DML（样本外）")),
                    ])
            }
            modelRow
            Rule()
            dataset
            if !model.normalisePredictors.isEmpty {
                variables
            }
            FormRow(
                language.text("Resample draws", "重采样次数"),
                help: language.text(
                    "More draws make the normalised series smoother and the run longer.",
                    "次数越多，归一化序列越平滑，耗时越长。")
            ) {
                SamplesStepper(model: model)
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

    @ViewBuilder private var modelRow: some View {
        if dml {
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
                    "Monte Carlo normalisation applies the model trained on the Model page.",
                    "蒙特卡洛归一化使用“模型”页训练的模型。"),
                tone: .accent
            ) {
                Button(language.text("Go to Model", "前往模型")) { model.panel = .model }
            }
        }
    }

    private var dataset: some View {
        FormRow(
            language.text("Resample from", "重采样数据"),
            help: model.poolSource == "custom"
                ? language.text(
                    "The resampled variables are drawn from this file, which needs a column for each. Calendar variables can be derived from its date column.",
                    "参与重采样的变量从该文件中抽取，文件需包含对应的列。时间变量可由其 date 列派生。")
                : language.text(
                    "The draws come from the table's own record.", "从当前数据表自身的记录中抽取。")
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

    private var variables: some View {
        let names = model.normalisePredictors
        return FormRow(
            language.text("Resample variables", "重采样变量"),
            help: language.text(
                "Ticked variables are drawn at random; the others keep each timestamp's own value. Resampling a time variable removes its cycle from the series.",
                "勾选的变量随机抽取，其余保持各时刻的原值。对时间变量重采样会从序列中去掉相应的周期。")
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
        if dml && !model.canFit {
            return language.text(
                "Complete the settings on Model", "请先在“模型”页完成设置")
        }
        if !dml && model.trained == nil {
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
                    "The dataset cannot supply the draws", "数据集无法提供重采样所需数据")
            }
        }
        return ""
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
                    ReadingCard(
                        title: language.text("The engine's reading", "引擎的解读"),
                        text: model.decompositionReading, language: language)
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
            FormRow(
                language.text("Method", "方法"),
                help: model.decomposeMethod == "emission"
                    ? language.text(
                        "Attributes the signal to one calendar component for each time variable ticked on Model.",
                        "按“模型”页勾选的时间变量，将信号归因到对应的时间成分。")
                    : language.text(
                        "Attributes the signal to each meteorological variable.",
                        "将信号归因到各个气象变量。")
            ) {
                Segments(
                    label: language.text("Method", "方法"), selection: $model.decomposeMethod,
                    options: [
                        ("emission", language.text("Emission", "排放")),
                        ("meteorology", language.text("Meteorology", "气象")),
                    ])
            }
            ValueRow(
                label: language.text("Target", "目标"),
                value: model.target.isEmpty ? "—" : model.target, mono: true)
            ValueRow(
                label: language.text("Covariates", "协变量"),
                value: model.covariateList.isEmpty
                    ? "—" : model.covariateList.joined(separator: ", "),
                mono: true)
            ValueRow(
                label: language.text("Time variables", "时间变量"),
                value: model.timeList.isEmpty ? "—" : model.timeList.joined(separator: ", "),
                mono: true)
            ValueRow(
                label: language.text("Training", "训练"),
                value: model.fitSettings.summary(language))
            FormRow(language.text("Resample draws", "重采样次数")) {
                SamplesStepper(model: model)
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
        if model.trainingProblem != nil {
            return language.text(
                "Correct the training settings on Model", "请在“模型”页修正训练参数")
        }
        if model.decomposeMethod == "emission" && model.timeList.isEmpty {
            return language.text("Tick a time variable on Model", "请在“模型”页勾选时间变量")
        }
        return ""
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
                        }
                        .labelsHidden()
                        .frame(maxWidth: 260)
                    }
                    ValueRow(
                        label: language.text("File", "文件"),
                        value: (series.path as NSString).lastPathComponent, mono: true)
                    Rule()
                    ActionRow(
                        title: language.text("Run the trend test", "运行趋势检验"),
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
                    "Flag episodes in the normalised series with the interquartile-range rule; written to events.csv.",
                    "用四分位距规则在归一化序列上标记异常时段，写入 events.csv。")
            ) {
                if let series = model.series {
                    FormRow(language.text("Column", "列")) {
                        Picker(language.text("Column", "列"), selection: $model.seriesColumn) {
                            ForEach(series.columns.keys.sorted(), id: \.self) { Text($0).tag($0) }
                        }
                        .labelsHidden()
                        .frame(maxWidth: 260)
                    }
                }
                ValueRow(
                    label: language.text("Input", "输入"),
                    value: model.normalisedPath.map { ($0 as NSString).lastPathComponent } ?? "—",
                    mono: true)
                Rule()
                ActionRow(
                    title: language.text("Find events", "查找事件"),
                    symbol: "exclamationmark.magnifyingglass",
                    hint: model.normalisedPath == nil
                        ? language.text(
                            "Normalise or open a result CSV first", "请先运行归一化或打开结果 CSV")
                        : "",
                    running: model.busy,
                    disabled: model.normalisedPath == nil || model.busy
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
                        PreviewGrid(columns: events.columns, rows: events.preview)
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
            } else if model.normalisedPath == nil {
                NeedsSeriesCard(model: model)
            }
            ReadingCard(
                title: language.text("The engine's reading", "引擎的解读"),
                text: model.eventsReading, language: language)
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
    /// Whether the step resamples, and so takes a number of draws.
    var draws = false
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
            if draws {
                FormRow(language.text("Resample draws", "重采样次数")) {
                    SamplesStepper(model: model)
                }
            }
            Rule()
            ActionRow(
                title: action, symbol: symbol,
                hint: model.runArchive == nil
                    ? language.text(
                        "Choose the archive a training run wrote", "选择训练运行写出的档案")
                    : "",
                running: running,
                disabled: model.runArchive == nil || running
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
            RunArchiveCard(
                model: model,
                title: language.text("Rolling normalisation", "滚动归一化"),
                subtitle: language.text(
                    "The run's model applied to 14-day windows every 7 days, each resampled from its own period.",
                    "用本次运行的模型处理每 7 天滚动一次的 14 天窗口，各窗口只从自身时段的数据中重采样。"),
                action: language.text("Run the rolling normalisation", "运行滚动归一化"),
                draws: true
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
        }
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
                action: language.text("Compute partial dependence", "计算部分依赖")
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
        }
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
                symbol: "square.stack.3d.up", draws: true
            ) {
                await model.runUncertainty()
            }
            ReadingCard(
                title: language.text("Summary", "汇总"),
                text: model.uncertaintyText, language: language)
        }
    }
}

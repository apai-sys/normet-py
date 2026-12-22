import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Shared workflow subviews

private struct SeriesColumnRow: View {
    @Bindable var model: AppModel
    let series: SeriesPayload
    var body: some View {
        let L = model.language
        FormRow(L.text("Column", "列")) {
            Picker(L.text("Column", "列"), selection: $model.seriesColumn) {
                ForEach(series.columns.keys.sorted(), id: \.self) { Text($0).tag($0) }
                if model.hasLongTermSeries { Text(L.text("Long-term (separated)", "长期项（分离）")).tag("long-term") }
            }.pickerStyle(.menu).labelsHidden().frame(maxWidth: 260, alignment: .leading)
        }
    }
}

private struct ChronosRuntimeRows: View {
    @Bindable var model: AppModel
    var showDownloadNote = false
    var body: some View {
        let L = model.language
        SegmentRow(label: L.text("Device", "设备"),
                   help: L.text("Auto takes CUDA where present, else Apple's MPS, else the CPU.", "自动优先 CUDA，其次 Apple MPS，最后 CPU。"),
                   selection: $model.chronosDevice, options: [("auto", L.text("Auto", "自动")), ("cpu", "CPU"), ("mps", "MPS"), ("cuda", "CUDA")])
        FormRow(L.text("Checkpoint", "检查点"),
                help: L.text("The published Chronos checkpoint, or a saved checkpoint or LoRA adapter directory to load in its place.", "默认使用内置 Chronos 检查点；也可改建或 LoRA 适配器目录。")) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    FilePickRow(language: L, path: model.chronosModelPath, placeholder: L.text("Published checkpoint", "内置检查点")) {
                        if let p = chooseFile([.folder]) { model.chronosModelPath = p }
                    }
                    if model.chronosModelPath != nil { Button(L.text("Default", "默认")) { model.chronosModelPath = nil } }
                }
                if showDownloadNote { Caption(L.text("The first use downloads about 500 MB of weights.", "首次使用会下载约 500 MB 权重。")) }
            }
        }
    }
}

@MainActor private func finderIcon(_ path: String, _ tip: String, label: Bool = false) -> some View {
    let b = Button { revealInFinder(path) } label: { Image(systemName: "folder") }.buttonStyle(.borderless)
    return Group { if label { b.helpAndLabel(tip) } else { b.help(tip) } }
}

// MARK: - Model

struct ModelPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    private var candidates: [FieldSummary] {
        (model.table?.numericFields ?? []).filter { $0.name != model.target && !AppModel.calendarVariables.contains($0.name) }
    }

    var body: some View {
        if model.table == nil {
            Page { NeedsTableCard(model: model) }
        } else {
            WorkbenchSplit(model: model) {
                variables
                training
            } results: {
                if model.trained != nil {
                    TrainedModelCard(model: model)
                } else {
                    EmptyCard(L.text("No trained model yet", "还没有已训练模型"), symbol: Panel.model.symbol,
                              message: L.text("Choose target, covariates and backend on the left, then click Train model (⌘R).", "在左侧选择目标列、协变量与后端参数，点击「训练模型」（或按 ⌘R）。")) {
                        Button { endEditing(); Task { await model.runTrain() } } label: {
                            Label(L.text("Train model", "训练模型"), systemImage: "play.fill")
                        }.prominent().controlSize(.large).disabled(!model.canFit)
                    }
                }
                CVCard(model: model)
            }
        }
    }

    private var variables: some View {
        Card(L.text("Variables", "变量"), subtitle: L.text("Choose the column to explain and the variables the model predicts it from.", "选择要解释的目标列，以及模型用来预测它的变量。")) {
            ColumnMenuRow(label: L.text("Target", "目标"), selection: $model.target, columns: (model.table?.numericFields ?? []).map(\.name), width: 260)
            Rule()
            FormRow(L.text("Covariates", "协变量")) {
                VStack(alignment: .leading, spacing: 10) {
                    Flow(spacing: 6) {
                        Button(L.text("All", "全选")) { model.covariates = Set(candidates.map(\.name)) }
                        Button(L.text("Meteorology only", "仅气象")) { model.covariates = Set(candidates.filter { $0.role == "met" }.map(\.name)) }
                        Button(L.text("None", "清空")) { model.covariates = [] }
                        Caption(L.text("\(model.covariateList.count)/\(candidates.count)", "已选 \(model.covariateList.count)/\(candidates.count)"))
                    }.controlSize(.small)
                    CovariateChips(model: model, fields: candidates)
                    Divider()
                    if model.usesWorldModel {
                        Caption(L.text("The world model builds its own calendar terms (trend, daily and weekly cycles, and an annual cycle for records of 180 days or more), so no time variables are chosen.",
                                       "世界模型自行构造日历项（趋势、日周期、周周期，记录不少于 180 天时另有年周期），无需选择时间变量。"))
                    } else { timeVariables }
                }
            }
        }
    }

    private var timeVariables: some View {
        VStack(alignment: .leading, spacing: 10) {
            Flow(spacing: 6) {
                Text(L.text("Time variables", "时间变量")).font(.callout.weight(.medium))
                Button(L.text("All", "全选")) { model.timeVariables = Set(AppModel.calendarVariables) }
                Button(L.text("None", "清空")) { model.timeVariables = [] }
                Caption(L.text("\(model.timeList.count)/\(AppModel.calendarVariables.count)", "已选 \(model.timeList.count)/\(AppModel.calendarVariables.count)"))
            }.controlSize(.small)
            TimeVariableChips(model: model)
            Caption(L.text("Derived from the timestamps and learned from like any covariate. What is resampled is chosen on Normalise.",
                           "由时间戳派生，与协变量一样作为模型的预测变量。哪些变量参与重采样在“归一化”页选择。"))
            if model.timeList.isEmpty {
                Notice(L.text("No time variables chosen", "未选择时间变量"),
                       message: L.text("The model learns from the covariates alone. If every one of them is resampled, the normalised series will be nearly flat.", "模型只能从协变量中学习。如果它们全部参与重采样，归一化序列将接近一条平线。"), tone: .warning)
            }
        }
    }

    private var training: some View {
        Card(L.text("Fit", "拟合"), subtitle: L.text("The machine-learning backend and its parameters.", "机器学习后端及其参数。")) {
            SegmentRow(label: L.text("Backend", "后端"), selection: $model.backend,
                       options: [("lightgbm", "LightGBM"), ("flaml", "FLAML AutoML"), (FitSettings.worldModel, L.text("World model (fast track)", "世界模型（快轨）"))])
            Rule()
            if model.usesWorldModel {
                Text(L.text("Fits in milliseconds, with no hyperparameter search. Normalisation averages the model over the weather without random draws, so a rerun gives the same series. The saved model is fitted to all rows; its held-out skill comes from a second fit to the training share below.",
                            "毫秒级拟合，无需超参数搜索。归一化时对天气取平均且不做随机抽样，重复运行得到相同序列。保存的模型用全部数据行拟合；留出集指标来自按下方训练比例做的另一次拟合。"))
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else if model.backend == "flaml" { FlamlFields(model: model) } else { LightGBMFields(model: model) }
            Rule()
            SplitFields(model: model)
            if !model.trainingIsDefault {
                HStack {
                    Spacer(minLength: 0)
                    Button { endEditing(); model.restoreTrainingDefaults() } label: { Label(L.text("Restore defaults", "恢复默认值"), systemImage: "arrow.counterclockwise") }.controlSize(.small)
                }
            }
            Rule()
            ActionRow(title: L.text("Train model", "训练模型"), hint: hint, shortcut: "⌘R", running: model.busy, disabled: !model.canFit, endEdit: true, task: model.runTrain)
        }
    }

    private var hint: String {
        if model.busy { return L.text("A job is running", "有任务正在运行") }
        if model.target.isEmpty { return L.text("Choose a target", "请选择目标列") }
        if model.tablePath == nil { return L.text("Open a table first", "请先打开表格") }
        if model.covariateList.isEmpty { return L.text("Choose at least one covariate", "请至少选择一个协变量") }
        return model.trainingProblem.map { L.text($0.0, $0.1) } ?? ""
    }
}

struct TrainedModelCard: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        if let trained = model.trained {
            Card(L.text("Trained model", "已训练模型"), subtitle: "\(trained.settings.target) · \(trained.settings.summary(L))") {
                if model.modelIsStale {
                    Notice(L.text("The settings above have changed since this model was trained", "上方设置在该模型训练之后有改动"),
                           message: L.text("Train again to use them. Until then Normalise uses this model.", "重新训练后生效。在此之前“归一化”页仍使用该模型。"), tone: .warning)
                }
                if let test = model.statistic("testing") {
                    let train = model.statistic("training")
                    TileGrid(minimum: 140) {
                        tile(L.text("Held-out R²", "留出集 R²"), test.r2, train?.r2, "%.3f")
                        tile(L.text("Held-out RMSE", "留出集 RMSE"), test.rmse, train?.rmse, "%.4g")
                        tile(L.text("Held-out bias", "留出集偏差"), test.bias, train?.bias, "%.3g")
                        StatTile(label: L.text("Held-out rows", "留出行数"), value: test.rows?.formatted() ?? "—",
                                 detail: train?.rows.map { L.text("training \($0.formatted())", "训练 \($0.formatted())") } ?? "")
                    }
                }
                ValueRow(label: L.text("Predictors", "预测变量"), value: trained.settings.predictors.joined(separator: ", "), mono: true)
                HStack(spacing: 12) {
                    Button { model.panel = .normalise } label: { Label(L.text("Go to Normalise", "前往归一化"), systemImage: Panel.normalise.symbol) }.prominent().controlSize(.large)
                    Spacer(minLength: 0); PathChip(path: trained.runPath, revealLabel: L.text("Show in Finder", "在访达中显示"))
                }
            }
        }
    }
    private func tile(_ label: String, _ test: Double?, _ train: Double?, _ fmt: String) -> StatTile {
        StatTile(label: label, value: fmtVal(test, fmt), detail: train == nil ? "" : L.text("training \(fmtVal(train, fmt))", "训练 \(fmtVal(train, fmt))"))
    }
}

struct CVCard: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        Card(L.text("Walk-forward validation", "前向验证"),
             subtitle: L.text("Refit the same model fold by fold on the past, test on the block that follows, and compare with the random split's R².", "按时间顺序逐折重拟合：只用过去训练、紧随其后的区块检验，并与随机切分的 R² 对比。")) {
            HStack(spacing: 18) {
                NumberStepper(label: L.text("Folds", "折数"), value: $model.cvFolds, range: 2...12)
                HStack(spacing: 8) { Text(L.text("Gap", "间隔")).foregroundStyle(.secondary); NumberStepper(label: L.text("Gap", "间隔"), value: $model.cvGap, range: 0...336) }
                Spacer(minLength: 0); Caption(L.text("\(model.cvFolds) folds · gap \(model.cvGap) rows", "\(model.cvFolds) 折 · 间隔 \(model.cvGap) 行"))
            }
            if model.usesWorldModel {
                Caption(L.text("normet cv accepts the LightGBM and FLAML backends only; switch the backend on the Fit card to validate here.", "normet cv 只接受 LightGBM 与 FLAML 后端；请在上方“拟合”卡片切换后端后再验证。"))
            }
            Rule()
            ActionRow(title: L.text("Run the folds", "运行前向验证"), symbol: "arrow.triangle.2.circlepath", hint: cvHint,
                      running: model.busy, disabled: !model.canFit || model.usesWorldModel || model.busy, task: model.runCV)
            if !model.cvR2.isEmpty {
                Rule()
                if let v = verdict { Notice(v.title, message: v.message, tone: v.tone) }
                Chart(Array(model.cvR2.enumerated()), id: \.offset) { item in
                    BarMark(x: .value("Fold", "F\(item.offset + 1)"), y: .value("R²", item.element))
                        .foregroundStyle(item.element < 0 ? Theme.serious : Theme.series1).cornerRadius(2)
                }
                .standardChartAxes(xCount: model.cvR2.count, yCount: 4)
                .chartYAxisLabel(L.text("Held-out R²", "留出集 R²")).frame(height: 160)
            }
            if !model.cvReading.isEmpty { MonoBlock(text: model.cvReading) }
        }
    }

    private var cvHint: String {
        if model.busy { return L.text("A job is running", "有任务正在运行") }
        if model.usesWorldModel { return L.text("Not available for the world model", "世界模型不适用") }
        if model.tablePath == nil { return L.text("Open a table first", "请先打开表格") }
        if model.target.isEmpty { return L.text("Choose a target", "请选择目标列") }
        return model.covariateList.isEmpty ? L.text("Choose at least one covariate", "请至少选择一个协变量") : ""
    }

    private var verdict: (title: String, message: String, tone: Tone)? {
        guard let median = model.cvMedianR2 else { return nil }
        let m = fmtVal(median)
        let nums = model.cvHoldoutR2.map { L.text("Median fold R² \(m); random-split held-out R² \(fmtVal($0)).", "各折 R² 中位数 \(m)；随机切分留出集 R² \(fmtVal($0))。") } ?? L.text("Median fold R² \(m).", "各折 R² 中位数 \(m)。")
        if model.cvFlattersModel {
            return (L.text("The random split flatters the model", "随机切分高估了模型"), nums + " " + L.text("Neighbouring hours were in both parts of the split. Trust the folds.", "相邻小时同时落在切分的两侧。请以前向折为准。"), .warning)
        }
        if median >= 0.7 { return (L.text("The folds agree with the split", "前向折与随机切分一致"), nums, .good) }
        if median >= 0.5 { return (L.text("Moderate fold skill", "前向折技能中等"), nums, .warning) }
        return (L.text("Weak fold skill", "前向折技能较弱"), nums, .serious)
    }
}

struct CovariateChips: View {
    @Bindable var model: AppModel; let fields: [FieldSummary]
    var body: some View { Flow(spacing: 6) { ForEach(fields) { ToggleChip($0.name, in: $model.covariates, help: $0.role) } } }
}

struct TimeVariableChips: View {
    @Bindable var model: AppModel
    var body: some View { Flow(spacing: 6) { ForEach(AppModel.calendarVariables, id: \.self) { ToggleChip($0, in: $model.timeVariables, detail: Self.meaning(of: $0, model.language)) } } }
    static func meaning(of name: String, _ language: Language) -> String {
        switch name {
        case "date_unix": language.text("trend", "长期趋势"); case "day_julian": language.text("season", "季节")
        case "weekday": language.text("week", "周内"); case "hour": language.text("day", "日内"); default: ""
        }
    }
}

struct ToggleChip: View {
    let text: String; let on: Bool; var help = "", detail = ""; let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: on ? "checkmark.circle.fill" : "circle").imageScale(.small).foregroundStyle(on ? Theme.accent : Theme.mutedText)
                Text(text).font(.callout.monospaced())
                if !detail.isEmpty { Text(detail).font(.caption).foregroundStyle(.secondary) }
            }
            .padding(.horizontal, 10).padding(.vertical, 4)
            .background(on ? Theme.accentWash : Theme.inset, in: Capsule())
            .overlay { Capsule().strokeBorder(on ? Theme.accent.opacity(0.45) : Theme.hairline) }.contentShape(Capsule())
        }.buttonStyle(.plain).help(help).accessibilityAddTraits(on ? [.isSelected] : [])
    }
}
extension ToggleChip {
    init(_ text: String, isOn: Binding<Bool>, help: String = "", detail: String = "") {
        self.init(text: text, on: isOn.wrappedValue, help: help, detail: detail) { isOn.wrappedValue.toggle() }
    }
    init(_ item: String, in set: Binding<Set<String>>, help: String = "", detail: String = "") {
        self.init(text: item, on: set.wrappedValue.contains(item), help: help, detail: detail) {
            if set.wrappedValue.contains(item) { set.wrappedValue.remove(item) } else { set.wrappedValue.insert(item) }
        }
    }
}

struct SamplesStepper: View {
    @Bindable var model: AppModel
    var body: some View { NumberStepper(label: model.language.text("Resample draws", "重采样次数"), value: $model.samples, range: 5...1000, step: 5) }
}

struct NeedsTableCard: View {
    @Bindable var model: AppModel; var offersResult = false
    var body: some View {
        let L = model.language
        EmptyCard(L.text("Open a table first", "请先打开表格"), symbol: "tablecells", message: L.text("This step reads the table's columns.", "这一步需要读取表格的列。")) {
            HStack(spacing: 10) {
                Button { NormetFileActions.openDialog(model) } label: { Label(L.text("Open a table…", "打开表格…"), systemImage: "folder") }.prominent().controlSize(.large)
                if let first = model.examples.first { Button(L.text("Use \(first.title)", "使用 \(first.title)")) { Task { await model.load(example: first.key) } }.controlSize(.large) }
                if offersResult { OpenResultButton(model: model).controlSize(.large) }
            }
        }
    }
}

struct NeedsSeriesCard: View {
    @Bindable var model: AppModel
    var body: some View {
        let L = model.language
        EmptyCard(L.text("No normalised series yet", "还没有归一化序列"), symbol: "waveform.path.ecg",
                  message: L.text("Normalise the table with a trained model, or open a result file a run wrote earlier.", "用训练好的模型对表格做归一化，或打开之前运行写出的结果文件。")) {
            HStack(spacing: 10) {
                Button { model.panel = .normalise } label: { Label(L.text("Go to Normalise", "前往归一化"), systemImage: Panel.normalise.symbol) }.prominent().controlSize(.large)
                OpenResultButton(model: model).controlSize(.large)
            }
        }
    }
}

struct OpenResultButton: View {
    @Bindable var model: AppModel
    var body: some View {
        Button { if let p = chooseFile([.commaSeparatedText]) { Task { await model.readResult(p) } } } label: {
            Label(model.language.text("Open a result CSV…", "打开结果 CSV…"), systemImage: "doc.badge.arrow.up")
        }
    }
}

struct SeriesCard: View {
    let title: String; let payload: SeriesPayload; let names: [String]; let language: Language
    var context: Set<String> = SeriesChart.referenceNames; var dashed: Set<String> = []; var detail = ""
    var onPrintFigure: (() -> Void)? = nil
    var body: some View {
        let counts = language.text("\(payload.rows.formatted()) rows · \(payload.shown.formatted()) drawn", "\(payload.rows.formatted()) 行 · 绘制 \(payload.shown.formatted()) 点")
        Card(title, subtitle: detail.isEmpty ? counts : "\(detail) · \(counts)") {
            SeriesChart(payload: payload, names: names, language: language, context: context, dashed: dashed, onPrintFigure: onPrintFigure)
        } accessory: { finderIcon(payload.path, language.text("Show the file in Finder", "在访达中显示文件"), label: true) }
    }
}

struct ReadingCard: View {
    let title, text: String; let language: Language
    var body: some View {
        if !text.isEmpty {
            Card(title) { MonoBlock(text: text) } accessory: { CopyButton(text: text, label: language.text("Copy", "复制"), copiedLabel: language.text("Copied", "已复制")) }
        }
    }
}

// MARK: - Normalise

struct NormalisePanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        if model.table == nil && model.series == nil {
            Page { NeedsTableCard(model: model, offersResult: true) }
        } else {
            WorkbenchSplit(model: model) {
                if model.table != nil {
                    NormaliseSetupCard(model: model)
                    if model.zeroShotEngine { ChronosBacktestCard(model: model) }
                } else {
                    NeedsTableCard(model: model, offersResult: true)
                }
            } results: {
                if let series = model.series {
                    PanelBar {
                        OpenResultButton(model: model)
                        Button { Task { await model.readResult(series.path) } } label: { Label(L.text("Reload", "重新读取"), systemImage: "arrow.clockwise") }
                        Spacer(minLength: 0); PathChip(path: series.path)
                    }
                    if model.seriesIsFromEarlierModel {
                        Notice(L.text("This series was made with an earlier model", "该序列由此前的模型生成"),
                               message: L.text("Run Normalise again to use the model trained last.", "重新运行归一化即可使用最新训练的模型。"), tone: .warning)
                    }
                    SubTabBar(items: normaliseSubTabs, selection: $model.normaliseSubTab)
                    if model.normaliseSubTab == "diagnostics" {
                        separability
                        auditCard(L.text("Thermal mediation (T → E → Y)", "温度中介审计（T → E → Y）"),
                                  L.text("Regression Kink Design (RKD/HDD) screening the temperature response for a heating-type kink. A kink fits winter space heating, but also semi-volatile partitioning (ammonium nitrate); confirm heating with independent evidence.", "用拐点回归（RKD/HDD）筛查温度响应中的供暖型拐点。拐点与冬季供暖相符，也与半挥发物种的气粒分配（硝酸铵）相符；归因于供暖需要独立证据。"),
                                  L.text("Check mediation", "检查温度中介"), "thermometer.medium",
                                  model.auditMediationParams() == nil ? L.text("Needs a table with a temperature column (t2m / temp)", "需要包含温度列（t2m / temp）的数据表") : "",
                                  model.auditMediationParams() == nil || model.busy,
                                  L.text("Over-adjustment risk: \(model.mediationAuditRisk.uppercased())", "过度调整风险：\(model.mediationAuditRisk.uppercased())"),
                                  model.mediationAuditWarnings, model.mediationAuditText, model.runAuditMediation)
                        auditCard(L.text("Nocturnal BLH / EIV leakage", "夜间 BLH 测量误差审计（EIV）"),
                                  L.text("Contrasts afternoon convective boundary layer anchor trends (13:00–16:00 LT) against nocturnal SBL trends and stability-proxy residual leakage.", "对比午后充分混合层基准趋势（13:00–16:00）与夜间稳定边界层趋势，检验再分析 BLH 测量误差泄漏。"),
                                  L.text("Check EIV", "检查 EIV 泄漏"), "moon.stars",
                                  model.normalisedPath == nil ? L.text("Needs a normalised series", "需要先生成归一化序列") : "",
                                  model.auditEIVParams() == nil || model.busy,
                                  L.text("EIV leakage severity: \(model.eivAuditSeverity.uppercased())", "EIV 泄漏程度：\(model.eivAuditSeverity.uppercased())"),
                                  model.eivAuditWarnings, model.eivAuditText, model.runAuditEIV)
                    } else {
                        SeriesCard(title: L.text("Observed and normalised", "观测与归一化序列"), payload: series, names: series.drawable(["observed", "normalised", "factual"]), language: L,
                                   onPrintFigure: model.availableFigureKinds.contains("normalise") ? { model.openPrintFigure(kind: "normalise") } : nil)
                        ReadingCard(title: L.text("The engine's reading", "引擎的解读"), text: model.reading, language: L)
                    }
                } else {
                    EmptyCard(L.text("No normalised series yet", "还没有归一化序列"), symbol: Panel.normalise.symbol,
                              message: L.text("Configure method and resampling on the left and run Normalise (⇧⌘R), or open a previous result CSV.", "在左侧选择方法与重采样设置后运行归一化（⇧⌘R），或打开之前运行写出的结果文件。")) {
                        OpenResultButton(model: model).controlSize(.large)
                    }
                }
            }
        }
    }

    private var normaliseSubTabs: [SubTabBar.Item] {
        let hasAudit = !model.separabilityText.isEmpty || !model.mediationAuditText.isEmpty || !model.eivAuditText.isEmpty
        let hasWarn = !model.separabilityWarnings.isEmpty || !model.mediationAuditWarnings.isEmpty || !model.eivAuditWarnings.isEmpty
        return [
            .init(id: "series", title: L.text("Series & Reading", "归一化序列"), symbol: "waveform.path.ecg"),
            .init(id: "diagnostics", title: L.text("Separability & Causal Audits", "可分离性与因果审计"), symbol: "checkmark.shield",
                  dot: hasWarn ? Theme.warning : (hasAudit ? Theme.good : nil)),
        ]
    }

    private func auditCard(_ title: String, _ subtitle: String, _ action: String, _ symbol: String, _ hint: String,
                           _ disabled: Bool, _ warningsTitle: String, _ warnings: [String], _ text: String,
                           _ run: @escaping @MainActor () async -> Void) -> some View {
        Card(title, subtitle: subtitle) {
            ActionRow(title: action, symbol: symbol, hint: hint, running: model.busy, disabled: disabled, task: run)
            if !text.isEmpty {
                Rule()
                if !warnings.isEmpty { Notice(warningsTitle, message: warnings.joined(separator: "\n"), tone: .warning) }
                MonoBlock(text: text)
            }
        }
    }

    private var separability: some View {
        Card(L.text("Counterfactual separability", "反事实可分离性"),
             subtitle: L.text("Before quoting a trend: how much weather was removed, whether the meteorology still explains what is left, and the residual separability bounds.", "引用趋势之前：去除了多少天气影响、剩余部分是否仍受气象解释，以及残差可分离性的界限。")) {
            ActionRow(title: L.text("Check separability", "检查可分离性"), symbol: "checkmark.shield",
                      hint: model.separabilityRun == nil ? L.text("Needs the run archive that holds the model", "需要保存模型的运行档案") : "",
                      running: model.busy, disabled: model.separabilityRun == nil || model.normalisedPath == nil || model.busy, task: model.runDiagnose)
            HStack(spacing: 12) {
                ToggleChip(L.text("Nonlinear weather response", "非线性气象响应"), isOn: $model.separabilityNonlinear,
                           help: L.text("Fits a second, nonlinear weather model to bound how much of the residual it explains; off reports the linear bound only.", "再拟合一个非线性气象模型，给出残差可被解释的上界；关闭时只报告线性界限。"))
                Text(L.text("Seed", "种子")).font(.callout).foregroundStyle(.secondary)
                NumberStepper(label: L.text("Seed", "种子"), value: $model.separabilitySeed, range: 0...999_999)
            }
            if !model.separabilityText.isEmpty {
                Rule()
                if !model.separabilityWarnings.isEmpty { Notice(L.text("\(model.separabilityWarnings.count) warnings", "\(model.separabilityWarnings.count) 条警告"), message: model.separabilityWarnings.joined(separator: "\n"), tone: .warning) }
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Weather removed (linear)", "天气去除（线性）"), value: fmtVal(model.separabilityMrf))
                    StatTile(label: L.text("Warnings", "警告数"), value: "\(model.separabilityWarnings.count)")
                }
                MonoBlock(text: model.separabilityText)
            }
        }
    }
}

struct NormaliseSetupCard: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    private var ownModel: Bool { model.normaliseFitsItsOwnModel }
    private var engine: Binding<String> { Binding(get: { model.effectiveEngine }, set: { model.normaliseEngine = $0 }) }
    private var integrationBinding: Binding<String> { Binding(get: { model.effectiveIntegration }, set: { model.normaliseIntegration = $0 }) }

    var body: some View {
        Card(L.text("Normalisation", "归一化"),
             subtitle: L.text("Average the model's predictions over the values the chosen variables take, which removes their effect from the series.", "让所选变量取不同的值并对模型预测取平均，从序列中去掉它们的影响。")) {
            FormRow(L.text("Method", "方法"), help: methodHelp) {
                if model.normaliseEngines.count > 3 {
                    Picker(L.text("Method", "方法"), selection: engine) { ForEach(model.normaliseEngines, id: \.self) { Text(title(of: $0)).tag($0) } }.pickerStyle(.menu).labelsHidden().fixedSize()
                } else if model.normaliseEngines.count > 1 {
                    Segments(label: L.text("Method", "方法"), selection: engine, options: model.normaliseEngines.map { ($0, title(of: $0)) })
                } else { Text(title(of: model.effectiveEngine)) }
            }
            modelRow
            if model.zeroShotEngine { chronosControls }
            if model.effectiveEngine == "standard" || model.effectiveEngine == "crossfit" {
                FormRow(L.text("Integration", "积分法"), help: integrationHelp) {
                    VStack(alignment: .leading, spacing: 8) {
                        let opts = [("auto", L.text("Auto", "自动")), ("fast", L.text("Fast", "快轨"))] + (model.trained?.settings.isWorldModel == true ? [("exact", L.text("Exact", "解析"))] : [])
                        Segments(label: L.text("Integration", "积分法"), selection: integrationBinding, options: opts)
                        if !model.resamplesAllTogether && ["fast", "auto"].contains(model.effectiveIntegration) {
                            NumberStepper(label: L.text("Strata", "分层数"), value: $model.normaliseStrata, range: 2...400, step: 1)
                            NumberStepper(label: L.text("Anchors", "锚点数"), value: $model.normaliseAnchors, range: 0...400, step: 1)
                        }
                    }
                }
            }
            if model.effectiveEngine == "ox" { oxColumns }
            if model.effectiveEngine == "regime" { precursorTicks }
            if model.effectiveEngine == "path" { pathConditionalControls }
            if model.effectiveEngine == "tracer" { tracerRatioControls }
            if model.effectiveEngine == "simex" { simexControls }
            if model.effectiveEngine == "dml" { dmlOptions }
            if model.effectiveEngine == "crossfit" {
                StepperRow(label: L.text("Folds", "分块数"), value: $model.crossfitFolds, range: 2...20,
                           help: L.text("Contiguous temporal blocks, each predicted by a model fitted outside it with an embargo buffer on both sides; short emission events are not absorbed by their own folds.", "连续时间块，每块由块外模型预测（两侧留隔离缓冲）；短时排放事件不会被自身所在块吸收。"))
            }
            if model.chemistryEngine { chemistryOptions }
            Rule()
            if model.tableOnlyEngine { ValueRow(label: L.text("Resample from", "重采样数据"), value: L.text("This table's own record", "当前数据表自身的记录")) } else { dataset }
            if !model.normalisePredictors.isEmpty { variables }
            if model.effectiveEngine == "mc" || model.chemistryEngine || model.effectiveEngine == "path" {
                FormRow(L.text("Resample draws", "重采样次数"), help: L.text("More draws reduce the Monte Carlo noise in the series and make the run longer.", "次数越多，序列中的蒙特卡洛噪声越小，耗时越长。")) { SamplesStepper(model: model) }
            }
            if model.effectiveEngine == "standard" || model.effectiveEngine == "mc" { autoSampling }
            Rule()
            ActionRow(title: L.text("Normalise", "运行归一化"), hint: hint, shortcut: "⇧⌘R", running: model.busy, disabled: !model.canNormalise, endEdit: true, task: model.runNormalise)
        }
    }

    @ViewBuilder private var autoSampling: some View {
        FormRow(L.text("Sampling", "抽样"),
                help: L.text("Stop when the Monte-Carlo convergence criterion holds instead of drawing a fixed count: batches of draws are added until the per-date relative standard error (or the global mean) stays inside the tolerance for several checks.",
                             "达到蒙特卡洛收敛判据即停止，而非固定抽样次数：逐批增加抽样，直到逐时刻相对标准误（或全局均值）连续数次落在容差内。")) {
            Toggle(L.text("Stop when converged", "收敛即停"), isOn: $model.normaliseAuto).toggleStyle(.switch)
        }
        if model.normaliseAuto {
            VStack(alignment: .leading, spacing: 8) {
                Segments(label: L.text("Criterion", "判据"), selection: $model.normaliseConvergenceMetric, options: [("series", L.text("Per-date RSE", "逐时刻 RSE")), ("global", L.text("Global mean", "全局均值"))])
                HStack(spacing: 12) {
                    TextField(L.text("Tolerance (engine default)", "容差（留空取引擎默认）"), text: $model.normaliseTolerance).textFieldStyle(.roundedBorder).frame(maxWidth: 180)
                    NumberStepper(label: L.text("Checks", "连续检查"), value: $model.normaliseStreak, range: 0...10)
                }
                HStack(spacing: 12) {
                    NumberStepper(label: L.text("Batch", "每批抽样"), value: $model.normaliseBatchSize, range: 10...1000, step: 10)
                    NumberStepper(label: L.text("Max", "最多抽样"), value: $model.normaliseMaxSamples, range: 100...50000, step: 100)
                }
            }
        }
    }

    private var integrationHelp: String {
        switch model.effectiveIntegration {
        case "fast": L.text("The weather is averaged over response-ranked strata, finer in the tails, with no random draws.", "按模型响应排序分层（两端更细）对天气取平均，不做随机抽样。")
        case "exact": L.text("The world model's joint weather effect is integrated analytically by quantile quadrature.", "世界模型的联合气象效应按分位数求积解析积分。")
        default: L.text("The engine's own route: the deterministic fast track where it applies, Monte Carlo only for options it cannot express.", "引擎自行选择：适用时走确定性快轨，只有快轨无法表达时才用蒙特卡洛。")
        }
    }

    private func title(of engine: String) -> String {
        switch engine {
        case "mc": L.text("Monte Carlo", "蒙特卡洛"); case "dml": L.text("DML (out-of-fold)", "DML（样本外）")
        case "crossfit": L.text("Cross-fit (blocked)", "交叉拟合（分块）"); case "ox": "Ox–NOx"
        case "regime": L.text("Regime", "体制条件"); case "path": L.text("Path-conditional (T→E→Y)", "条件路径（保留温驱排放）")
        case "tracer": L.text("Tracer ratio", "示踪物比值消元"); case "simex": L.text("SIMEX (EIV debias)", "SIMEX（误差去偏）")
        case "chronos": L.text("Chronos zero-shot", "Chronos 零样本"); default: L.text("Fast track", "快轨")
        }
    }

    private var methodHelp: String {
        switch model.effectiveEngine {
        case "mc": L.text("The trained model is held fixed and the variables are resampled at random.", "固定已训练的模型，对变量做随机重采样（蒙特卡洛）。")
        case "dml": L.text("Double machine learning: each point is predicted by a model that did not see it.", "双重机器学习：每个点由未见过它的模型预测。")
        case "crossfit": L.text("Temporally blocked out-of-fold normalisation: each block is predicted by a model that never saw it, so short emission events are not absorbed.", "时序分块样本外归一化：每块由从未见过它的模型预测，短时排放事件不会被吸收。")
        case "ox": L.text("Conserved Ox–NOx: Ox = O3 + NO2 and NOx = NO + NO2 are de-weathered, and Ox is repartitioned by the meteorology-marginalised NO2 fraction.", "守恒 Ox–NOx：分别对 Ox = O3 + NO2 与 NOx = NO + NO2 去气象化，再按气象边缘化的 NO2 比例重新分配 Ox。")
        case "regime": L.text("The target is de-weathered with the de-weathered trajectories of its primary tracers held fixed, keeping emission-driven regime changes.", "以一次示踪物去气象化后的轨迹为条件对目标物去气象化，保留排放驱动的体制变化。")
        case "path": L.text("Fits all covariates, then resamples only pure dispersion variables conditionally on bidirectional thermal/radiative variables P(M_disp | M_dual), preserving T -> E -> Y emissions.", "拟合全部协变量，仅在热力/辐射变量条件下对纯扩散变量重采样 P(M_disp | M_dual)，保留温度驱动排放。")
        case "tracer": L.text("Divides background-subtracted target excess by a co-emitted conservative tracer (CO, NOx, or Rn-222), algebraically cancelling dispersion and BLH measurement errors.", "将扣除本底后的目标增量除以共排保守示踪物（CO、NOx 或 Rn-222），直接代数消去物理扩散与 BLH 测量误差。")
        case "simex": L.text("Simulation–Extrapolation (SIMEX): perturbs noisy reanalysis covariates at increasing error levels and extrapolates back to zero measurement error.", "模拟外推（SIMEX）：在递增噪声水平下扰动含噪再分析协变量并外推回零误差极限。")
        case "chronos": L.text("Nothing is trained: the Chronos checkpoint conditions on the meteorology, which is marginalised by resampling. Needs the foundation extra.", "无需训练：Chronos 检查点以气象为条件，再通过重采样把气象边缘化。需要 foundation 附加依赖。")
        default: model.resamplesAllTogether
            ? L.text("The world model averages its weather response over the dataset by quadrature, without random draws.", "世界模型对气象响应在数据集取值上做求积平均，不做随机抽样。")
            : L.text("The trained model is held fixed and averaged over representative rows of the dataset, without random draws: a rerun gives the same series.", "固定已训练的模型，在数据集的代表性行上取平均，不做随机抽样：重复运行得到相同序列。")
        }
    }

    @ViewBuilder private var modelRow: some View {
        if model.zeroShotEngine { EmptyView() }
        else if ownModel { ValueRow(label: L.text("Model", "模型"), value: L.text("Fitted fold by fold with the settings on Model (\(model.fitSettings.summary(L)))", "按“模型”页设置逐折拟合（\(model.fitSettings.summary(L))）")) }
        else if let trained = model.trained {
            ValueRow(label: L.text("Model", "模型"), value: "\(trained.settings.target) · \(trained.settings.summary(L))")
            if model.modelIsStale {
                Notice(L.text("The settings on Model have changed since this model was trained", "“模型”页的设置在该模型训练之后有改动"), tone: .warning) { Button(L.text("Go to Model", "前往模型")) { model.panel = .model } }
            }
        } else {
            Notice(L.text("Train a model first", "请先训练模型"), message: L.text("Normalisation applies the model trained on the Model page.", "归一化使用“模型”页训练的模型。"), tone: .accent) { Button(L.text("Go to Model", "前往模型")) { model.panel = .model } }
        }
    }

    private func columnMenu(_ label: String, _ selection: Binding<String>, placeholder: String = "—") -> some View {
        HStack(spacing: 8) {
            Text(label).foregroundStyle(.secondary).frame(width: 52, alignment: .leading)
            Picker(label, selection: selection) { Text(placeholder).tag(""); ForEach(model.numericColumns, id: \.self) { Text($0).tag($0) } }.pickerStyle(.menu).labelsHidden().fixedSize()
            Spacer(minLength: 0)
        }
    }

    private var oxColumns: some View {
        FormRow(L.text("Species columns", "物种列"), help: L.text("Ox = O3 + NO2 and NOx = NO + NO2 are read from these columns. Without an NO leg NOx is taken as NO2.", "Ox = O3 + NO2 与 NOx = NO + NO2 由这些列计算；没有 NO 列时 NOx 按 NO2 处理。")) {
            VStack(alignment: .leading, spacing: 8) {
                columnMenu("O3", $model.oxO3Column); columnMenu("NO2", $model.oxNO2Column); columnMenu("NO", $model.oxNOColumn, placeholder: L.text("(none)", "（无）"))
                HStack(spacing: 8) {
                    Text(L.text("Units", "单位")).foregroundStyle(.secondary).frame(width: 52, alignment: .leading)
                    Segments(label: L.text("Units", "单位"), selection: $model.oxUnit, options: [("ug_m3", "µg m⁻³"), ("ppb", "ppb")])
                }
            }
        }
    }

    private var dmlOptions: some View {
        FormRow(L.text("DML options", "DML 选项"), help: L.text("Blocked out-of-fold fitting: how the folds are resampled and weighted. 0 keeps the engine's own values.", "分块样本外拟合：各折如何重采样与加权。0 表示使用引擎自身的值。")) {
            VStack(alignment: .leading, spacing: 8) {
                ToggleChip(L.text("Control variates", "控制变量"), isOn: $model.normaliseControlVariates, help: L.text("Regress each Monte-Carlo draw on a control to cut the resampling variance.", "把每次蒙特卡洛抽样对控制量回归，以降低重采样方差。"))
                HStack(spacing: 10) {
                    Caption(L.text("Blocks", "分块"))
                    Segments(label: L.text("Block resampling", "分块重采样"), selection: $model.normaliseBlockMode, options: [("independent", L.text("Independent", "独立")), ("markov", L.text("Markov", "马尔可夫"))])
                    NumberStepper(label: L.text("Block hours", "分块小时数"), value: $model.normaliseBlockHours, range: 0...720, step: 6); Caption(L.text("block hours (0 = engine)", "分块小时（0=引擎）"))
                }
                HStack(spacing: 10) {
                    DecimalField(label: L.text("Cutoff days", "截断天数"), value: $model.normaliseDMLCutoffDays); Caption(L.text("cutoff days (0 = engine)", "截断天数（0=引擎）"))
                    NumberStepper(label: L.text("Harmonics", "谐波数"), value: $model.normaliseDMLHarmonics, range: 0...6); Caption(L.text("harmonics (0 = engine)", "谐波数（0=引擎）"))
                }
            }
        }
    }

    private var chemistryOptions: some View {
        FormRow(L.text("Pairing", "配对"), help: L.text("The chemical engines pair each hour with a weather-matched counterfactual. 0 keeps the engine's own folds and cutoff.", "化学引擎为每个小时配对气象匹配的反事实。0 表示沿用引擎自身的折数与截断。")) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    Caption(L.text("Deweathering engine", "去气象引擎"))
                    Segments(label: L.text("Deweathering engine", "去气象引擎"), selection: $model.chemMethod, options: [("dml", "DML"), ("crossfit", L.text("Cross-fit", "交叉拟合")), ("standard", L.text("Standard", "标准"))])
                }
                HStack(spacing: 10) {
                    NumberStepper(label: L.text("Folds", "折数"), value: $model.chemSplits, range: 0...10); Caption(L.text("folds (0 = engine)", "折数（0=引擎）"))
                    DecimalField(label: L.text("Cutoff days", "截断天数"), value: $model.chemCutoffDays); Caption(L.text("cutoff days (0 = engine)", "截断天数（0=引擎）"))
                }
                HStack(spacing: 10) {
                    ToggleChip(L.text("Log1p space", "对数空间"), isOn: $model.chemLogTransform)
                    ToggleChip(L.text("Unpaired", "非配对"), isOn: $model.chemUnpaired, help: L.text("Use the level series rather than the paired contrast.", "使用水平序列而非配对反差。"))
                    ToggleChip(L.text("Write pair tables", "写出配对表"), isOn: $model.chemWritePairs, help: L.text("Save the intermediate Ox/NOx (or precursor) trajectories beside the result.", "在结果旁保存中间 Ox/NOx（或前体物）轨迹。"))
                }
            }
        }
    }

    private func columnToggleFlow(_ selection: Binding<Set<String>>) -> some View {
        Flow(spacing: 6) { ForEach(model.numericColumns, id: \.self) { ToggleChip($0, in: selection) } }
    }

    private var precursorTicks: some View {
        FormRow(L.text("Precursors", "前体物"), help: L.text("Their de-weathered trajectories define the chemical regime the target is conditioned on.", "它们去气象化后的轨迹定义了目标物去气象化所依据的化学体制。")) {
            columnToggleFlow($model.regimePrecursors)
        }
    }

    private var pathConditionalControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            FormRow(L.text("Thermal vars", "热力/辐射变量"), help: L.text("Bidirectional thermal/radiative variables held fixed at observed values and used to condition the dispersion kNN pool.", "固定在观测值上并用于条件 kNN 匹配的双向热力/辐射变量（如 t2m、ssrd、rh）。")) {
                columnToggleFlow($model.pathThermalVars)
            }
            FormRow(L.text("Conditioning", "条件设置")) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 12) {
                        NumberStepper(label: L.text("kNN k (0=auto)", "近邻 k（0=自动）"), value: $model.pathConditionalK, range: 0...1000, step: 10)
                        ToggleChip(L.text("Log-space (log1p)", "对数空间"), isOn: $model.pathLogTransform)
                    }
                    HStack(spacing: 12) {
                        ToggleChip(L.text("Decouple smooth T→Y (Estimand C)", "解耦平滑直接热力项（估计量 C）"), isOn: $model.pathDecoupleDirectThermal,
                                   help: L.text("Remove smooth direct thermal/chemical response via RKD while retaining non-smooth kinked heating emissions.", "利用拐点回归扣除平滑直接热力/化学响应，仅保留非光滑供暖排放。"))
                        if model.pathDecoupleDirectThermal { TextField(L.text("Base °C (auto)", "基准 °C（自动）"), text: $model.pathHeatingBase).frame(width: 112).textFieldStyle(.roundedBorder) }
                    }
                }
            }
        }
    }

    private var tracerRatioControls: some View {
        FormRow(L.text("Tracer ratio", "示踪物比值"), help: L.text("Co-emitted conservative primary tracer sharing the same dilution operator (CO, traffic NOx, or Rn-222).", "与目标物共享同一扩散算子的共排保守示踪物（如 CO、交通源 NOx 或 Rn-222）。")) {
            VStack(alignment: .leading, spacing: 8) {
                columnMenu(L.text("Tracer", "示踪物"), $model.tracerColumn)
                Segments(label: L.text("Background", "本底"), selection: $model.tracerBgMode, options: [("quantile", L.text("5% quantile", "5% 分位")), ("rolling_quantile", L.text("Rolling 5%", "滚动 5%")), ("0.0", "0")])
            }
        }
    }

    private var simexControls: some View {
        FormRow(L.text("SIMEX EIV", "SIMEX 误差设置"), help: L.text("Noisy covariate (e.g. ERA5 blh), error SD (relative log-SD under multiplicative mode), and extrapolant curve.", "含噪协变量（如 ERA5 blh）、误差标准差（乘性模式下为相对对数标准差）及外推曲线。")) {
            VStack(alignment: .leading, spacing: 8) {
                columnMenu(L.text("Noisy", "含噪列"), $model.simexNoisyVar)
                HStack(spacing: 12) {
                    Text(L.text("Noise SD", "误差 SD")).foregroundStyle(.secondary)
                    TextField("0.35", value: $model.simexNoiseSD, format: .number.precision(.fractionLength(2))).frame(width: 68).textFieldStyle(.roundedBorder)
                    NumberStepper(label: L.text("Replicates", "重复数"), value: $model.simexReplicates, range: 2...40, step: 2)
                }
                HStack(spacing: 12) {
                    Text(L.text("Error AR(1) ρ", "误差自相关 ρ")).foregroundStyle(.secondary)
                    TextField("0.00", value: $model.simexErrorAutocorr, format: .number.precision(.fractionLength(2))).frame(width: 68).textFieldStyle(.roundedBorder)
                    Caption(L.text("(0 = iid; e.g. 0.70 synoptic)", "（0=白噪声；如 0.70 天气尺度）"))
                }
                Segments(label: L.text("Error mode", "误差模型"), selection: $model.simexNoiseMode, options: [("multiplicative", L.text("Multiplicative", "乘性")), ("additive", L.text("Additive", "加性"))])
                Segments(label: L.text("Extrapolant", "外推曲线"), selection: $model.simexExtrap, options: [("quadratic", L.text("Quadratic", "二次")), ("rational", L.text("Rational", "有理函数")), ("linear", L.text("Linear", "线性"))])
            }
        }
    }

    private var chronosControls: some View {
        VStack(alignment: .leading, spacing: 12) {
            SegmentRow(label: L.text("Mode", "模式"),
                       help: model.chronosMode == "icn"
                        ? L.text("Future-only in-context normalisation (ICN-v1): each block's future weather is resampled and the checkpoint's forecast is re-read in context.", "仅干预未来的上下文内归一化（ICN-v1）：对每个区块的未来气象重采样，并在上下文中重读检查点预测。")
                        : L.text("The checkpoint conditions on past and future weather, which is resampled from the record.", "检查点同时以过去和未来的气象为条件，气象取值从记录中重采样。"),
                       selection: $model.chronosMode, options: [("deweather", L.text("Zero-shot", "零样本")), ("icn", L.text("In context (ICN)", "上下文内（ICN）"))])
            if model.chronosMode == "icn" {
                SegmentRow(label: L.text("Estimate", "估计"), help: L.text("Level reports the counterfactual series; paired keeps the observed event by adding the draw-derived weather contrast to the observation.", "Level 给出反事实序列；paired 将抽样得到的气象反差加到观测上，保留原有事件。"),
                           selection: $model.chronosEstimate, options: [("level", L.text("Level", "水平")), ("paired", L.text("Paired", "配对"))])
                MenuRow(label: L.text("Pairing", "配对方式"), help: L.text("How the observed series is re-based onto the counterfactual weather. Auto follows the engine: log-ratio under the log transform, ratio otherwise.", "观测序列如何重新锚定到反事实气象。自动遵循引擎规则：对数变换时为对数比，否则为比值。"),
                        selection: $model.chronosPairing, options: [("auto", L.text("Auto", "自动")), ("additive", L.text("Additive", "加性")), ("ratio", L.text("Ratio", "比值")), ("log_ratio", L.text("Log ratio", "对数比")), ("rank", L.text("Rank", "秩"))], width: nil)
                SegmentRow(label: L.text("Point estimate", "点估计"), help: L.text("The predictive fan's point forecast: its median, or the quantile mean, which removes part of the level bias under multiplicative noise.", "预测分布的点预测：中位数，或分位数均值（可去除乘性噪声下的部分水平偏差）。"),
                           selection: $model.chronosPointEstimate, options: [("median", L.text("Median", "中位数")), ("quantile_mean", L.text("Quantile mean", "分位数均值"))])
                FormRow(L.text("Options", "选项"), help: L.text("The log transform runs the pairing in log1p space; the surprise gate down-weights anchor draws whose own error is large.", "对数变换在 log1p 空间做配对；惊喜门控按锚点自身误差降低其抽样权重。")) {
                    VStack(alignment: .leading, spacing: 8) {
                        ToggleChip(L.text("Log1p space", "对数空间"), isOn: $model.chronosLogTransform)
                        ToggleChip(L.text("Debias residuals", "残差去偏"), isOn: $model.chronosDebiasResidual, help: L.text("Fit an out-of-fold corrector to the factual residuals and remove its weather contrast from level, paired and factual.", "对事实残差拟合样本外校正器，并从水平、配对与事实序列中去除其气象反差。"))
                        HStack(spacing: 8) {
                            ToggleChip(L.text("Surprise gate", "惊喜门控"), isOn: $model.chronosGateSurprise)
                            if model.chronosGateSurprise { DecimalField(label: L.text("Scale", "尺度"), value: $model.chronosSurpriseTau); Text("τ").font(.callout).foregroundStyle(.secondary) }
                        }
                    }
                }
            }
            StepperRow(label: L.text("Draws", "抽样次数"), value: $model.chronosDraws, range: 1...64, unit: L.text("forward passes", "次前向"),
                       help: L.text("Each draw is a full forward pass of the checkpoint, so this dominates the run time.", "每次抽样都是一次完整的检查点前向计算，决定主要耗时。"))
            FormRow(L.text("Window", "窗口"), help: L.text("The checkpoint's context and prediction lengths; 0 keeps its own.", "检查点的上下文与预测长度；0 使用其自身值。")) {
                HStack(spacing: 10) {
                    NumberStepper(label: L.text("Context", "上下文"), value: $model.chronosContextLength, range: 0...4096, step: 128); Caption(L.text("context", "上下文"))
                    NumberStepper(label: L.text("Prediction", "预测"), value: $model.chronosPredictionLength, range: 0...2048, step: 64); Caption(L.text("prediction", "预测"))
                }
            }
            TextRow(label: L.text("Interval levels", "区间水平"), placeholder: "0.1,0.5,0.9", text: $model.chronosQuantiles,
                    help: L.text("Comma-separated quantiles for the deweather outputs; empty keeps the checkpoint's levels.", "去气象化输出用的逗号分隔分位数；留空用检查点自带水平。"), mono: true, width: 180)
            if model.chronosMode == "icn" {
                FormRow(L.text("Draw bank", "抽样库"), help: L.text("Keep the raw ICN draws as a file, or read a stored set back and re-aggregate it on CPU without another model pass.", "把 ICN 原始抽样保存为文件，或读回已有抽样在 CPU 上重新聚合，无需再次前向。")) {
                    VStack(alignment: .leading, spacing: 8) {
                        ToggleChip(L.text("Save the raw draws", "保存原始抽样"), isOn: $model.chronosSaveBank, help: L.text("Writes draw_bank.pkl beside the result; a loaded bank takes precedence.", "在结果旁写出 draw_bank.pkl；已选读回文件时以读回为准。"))
                        HStack(spacing: 8) {
                            FilePickRow(language: L, path: model.chronosBankPath, placeholder: L.text("A saved draw bank", "已保存的抽样库")) { if let p = chooseFile([.data]) { model.chronosBankPath = p } }
                            if model.chronosBankPath != nil { Button(L.text("Clear", "清除")) { model.chronosBankPath = nil } }
                        }
                    }
                }
            }
            ChronosRuntimeRows(model: model, showDownloadNote: true)
            Rule()
            FormRow(L.text("Fine-tune", "微调"), help: L.text("Adapt the checkpoint to this record (needs the finetune extra; LoRA also needs peft). The adapted folder is saved, then used as this page's checkpoint.", "把检查点适配到当前记录（需 finetune 额外依赖，LoRA 还需 peft）。适配目录保存后即用作本页检查点。")) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        Segments(label: L.text("Mode", "模式"), selection: $model.finetuneMode, options: [("lora", "LoRA"), ("full", L.text("Full", "全量"))])
                        NumberStepper(label: L.text("Steps", "步数"), value: $model.finetuneSteps, range: 50...10_000, step: 50)
                    }
                    HStack(spacing: 10) {
                        NumberStepper(label: L.text("Batch size", "批大小"), value: $model.finetuneBatchSize, range: 0...256, step: 8); Caption(L.text("batch (0 = trainer)", "批（0=训练器）"))
                        DecimalField(label: L.text("Learning rate", "学习率"), value: $model.finetuneLearningRate); Caption(L.text("learning rate (0 = trainer)", "学习率（0=训练器）"))
                    }
                    HStack(spacing: 8) {
                        FilePickRow(language: L, path: model.finetuneOutput, placeholder: L.text("Output folder", "输出目录")) { if let p = chooseFile([.folder]) { model.finetuneOutput = p } }
                        Button(L.text("Fine-tune", "微调")) { endEditing(); Task { await model.runFinetune() } }.disabled(!model.canFinetune)
                    }
                    if let prob = model.finetuneProblem, !model.busy { Caption(prob.0) }
                }
            }
            Rule()
            FormRow(L.text("Save checkpoint", "保存检查点"), help: L.text("Write the page's checkpoint -- the built-in one, or the folder chosen above -- into a folder, so it can be archived or reused without loading the published weights again.", "把本页检查点（内置检查点或上方所选目录）写入一个目录，便于归档或复用，无需再次加载已发布的权重。")) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        FilePickRow(language: L, path: model.saveEstimatorOutput, placeholder: L.text("Output folder", "输出目录")) { if let p = chooseFile([.folder]) { model.saveEstimatorOutput = p } }
                        Button(L.text("Save", "保存")) { endEditing(); Task { await model.runSaveEstimator() } }.disabled(!model.canSaveEstimator)
                    }
                    if let note = model.saveEstimatorNote { Text(note).font(.caption.monospaced()).foregroundStyle(.secondary).lineLimit(2) }
                }
            }
        }
    }

    private var dataset: some View {
        FormRow(L.text("Resample from", "重采样数据"),
                help: model.poolSource == "custom"
                    ? L.text("The resampled variables take their values from this file, which needs a column for each. Calendar variables can be derived from its date column.", "参与重采样的变量取自该文件，文件需包含对应的列。时间变量可由其 date 列派生。")
                    : L.text("The values come from the table's own record.", "取值来自当前数据表自身的记录。")) {
            VStack(alignment: .leading, spacing: 8) {
                Segments(label: L.text("Resample from", "重采样数据"), selection: $model.poolSource, options: [("record", L.text("This table", "当前数据")), ("custom", L.text("Custom dataset", "自定义数据集"))])
                if model.poolSource == "custom" {
                    FilePickRow(language: L, path: model.poolPath, placeholder: L.text("CSV, Excel or Parquet", "CSV、Excel 或 Parquet")) {
                        if let p = chooseFile(AppModel.poolTypes) { Task { await model.choosePool(p) } }
                    }
                    if let pool = model.poolTable {
                        let span = pool.start.flatMap { s in pool.end.map { " · \(s.prefix(10)) – \($0.prefix(10))" } } ?? ""
                        Caption(L.text("\(pool.rows.formatted()) rows · \(pool.columns.count) columns", "\(pool.rows.formatted()) 行 · \(pool.columns.count) 列") + span)
                    }
                    if !model.poolMissing.isEmpty { Notice(L.text("Columns missing from the dataset", "数据集缺少以下列"), message: model.poolMissing.joined(separator: ", "), tone: .warning) }
                    if model.poolNeedsDate { Notice(L.text("DML needs a date column in the dataset", "DML 要求数据集包含 date 列"), tone: .warning) }
                }
            }
        }
    }

    @ViewBuilder private var variables: some View {
        if model.resamplesAllTogether {
            FormRow(L.text("Resample variables", "重采样变量"), help: L.text("A world model resamples all of its meteorological predictors together.", "世界模型将全部气象预测变量一起重采样。")) {
                Text(model.resampleList.joined(separator: ", ")).font(.callout.monospaced()).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
        } else {
            let names = model.normalisePredictors
            FormRow(L.text("Resample variables", "重采样变量"),
                    help: L.text("Ticked variables are averaged over the values the dataset holds; the others keep each timestamp's own value. Resampling a time variable removes its cycle from the series.", "勾选的变量在数据集的取值上取平均，其余保持各时刻的原值。对时间变量重采样会从序列中去掉相应的周期。")) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        Button(L.text("Covariates only", "仅协变量")) { model.resampleAll(nil) }
                        Button(L.text("All", "全选")) { model.resampleAll(true) }
                        Button(L.text("None", "清空")) { model.resampleAll(false) }
                        Spacer(minLength: 0); Caption(L.text("\(model.resampleList.count) of \(names.count) chosen", "已选 \(model.resampleList.count) / \(names.count)"))
                    }.controlSize(.small)
                    Flow(spacing: 6) {
                        ForEach(names, id: \.self) { name in
                            ToggleChip(text: name, on: model.resamples(name), detail: TimeVariableChips.meaning(of: name, L)) { model.resampleOverrides[name] = !model.resamples(name) }
                        }
                    }
                }
            }
        }
    }

    private var hint: String {
        if model.busy { return L.text("A job is running", "有任务正在运行") }
        if let p = model.zeroShotProblem { return p.0 }
        if model.zeroShotEngine { return model.resampleList.isEmpty ? L.text("Tick a variable to resample", "请至少勾选一个重采样变量") : "" }
        if ownModel && !model.canFit { return L.text("Complete the settings on Model", "请先在“模型”页完成设置") }
        if let p = model.chemistryProblem { return p.0 }
        if !ownModel && model.trained == nil { return L.text("Train a model on Model", "请先在“模型”页训练模型") }
        if model.resampleList.isEmpty { return L.text("Tick a variable to resample", "请至少勾选一个重采样变量") }
        if model.poolSource == "custom" {
            if model.poolTable == nil { return L.text("Choose the dataset", "请选择数据集") }
            if !model.poolMissing.isEmpty || model.poolNeedsDate { return L.text("The dataset cannot supply the resampled variables", "数据集无法提供重采样所需数据") }
        }
        return ""
    }
}

// MARK: - Chronos backtest

struct ChronosBacktestCard: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        Card(L.text("Probabilistic backtest", "概率回测"), subtitle: L.text("Roll the checkpoint over the record and score its quantiles against what happened.", "让检查点在记录上滚动预测，并按分位数与实际值评分。")) {
            HStack(spacing: 8) {
                NumberStepper(label: L.text("Horizon", "步长"), value: $model.backtestHorizon, range: 0...720)
                NumberStepper(label: L.text("Stride", "间隔"), value: $model.backtestStride, range: 0...720)
                Caption(L.text("0 uses the checkpoint's own", "0 表示使用检查点默认值"))
            }
            HStack(spacing: 10) {
                ToggleChip(L.text("Calibrate on the earlier half", "在前半段校准"), isOn: $model.backtestCalibrate)
                if model.backtestCalibrate { DecimalField(label: L.text("Calibration share", "校准比例"), value: $model.backtestCalibrationFrac) }
                ToggleChip(L.text("Write the per-anchor forecasts", "写出逐锚点预测"), isOn: $model.backtestPredictions,
                           help: L.text("Also writes backtest_predictions.csv: every anchor's forecast beside the observation.", "同时写出 backtest_predictions.csv：每个锚点的预测与观测。"))
                Spacer(minLength: 0)
                Button { endEditing(); Task { await model.runBacktest() } } label: { Label(L.text("Backtest", "回测"), systemImage: "checklist") }.disabled(!model.canBacktest)
            }
            if !model.backtestSummary.isEmpty { MonoBlock(text: model.backtestSummary) }
            if let payload = model.backtestByLead {
                BacktestCoverageChart(payload: payload)
                HStack(spacing: 8) { PathChip(path: payload.path, revealLabel: L.text("Show in Finder", "在访达中显示")); Caption(L.text("coverage by lead", "按步长的覆盖率")) }
            } else {
                Caption(L.text("Scores the checkpoint, not the normalisation; reports CRPS, the PIT KS statistic and the 50/80/90 % intervals' coverage.", "评价检查点本身而非归一化结果；报告 CRPS、PIT KS 统计量以及 50/80/90% 区间的覆盖率。"))
            }
            if let cal = model.backtestCalibration {
                CalibrationChart(payload: cal)
                HStack(spacing: 8) {
                    PathChip(path: cal.path, revealLabel: L.text("Show in Finder", "在访达中显示"))
                    Caption(L.text("reliability: mean forecast against mean outcome, whisker p10-p90 · worst |bias| \(String(format: "%.2f", cal.biasMax))", "可靠性：平均预测对平均观测，须线为 p10–p90 · 最大 |偏差| \(String(format: "%.2f", cal.biasMax))"))
                }
            }
        }
    }
}

struct BacktestCoverageChart: View {
    let payload: SeriesPayload
    private var points: [(lead: Double, cov: Double)] {
        zip(payload.columns["lead"] ?? [], payload.columns["coverage_80"] ?? []).compactMap { l, c in guard let x = l, let y = c else { return nil }; return (x, y) }
    }
    var body: some View {
        Chart {
            RuleMark(y: .value("nominal", 0.8)).foregroundStyle(Theme.baseline).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(points, id: \.lead) { LineMark(x: .value("lead", $0.lead), y: .value("coverage", $0.cov)).foregroundStyle(Theme.series1).lineStyle(StrokeStyle(lineWidth: 1.6, lineJoin: .round)) }
        }
        .chartXAxisLabel(position: .bottom, alignment: .center) { Text("lead").font(.caption2).foregroundStyle(Theme.mutedText) }
        .standardChartAxes(xCount: 5, yCount: 4)
        .frame(minHeight: 180).accessibilityLabel("coverage of the 80 percent interval by lead")
    }
}

struct CalibrationChart: View {
    let payload: CalibrationPayload
    private var bounds: (low: Double, high: Double) {
        let vals = payload.points.flatMap { [$0.x, $0.y, $0.low, $0.high] }
        guard let lo = vals.min(), let hi = vals.max() else { return (0, 1) }
        return lo == hi ? (lo - 1, hi + 1) : (lo, hi)
    }
    var body: some View {
        let b = bounds
        Chart {
            LineMark(x: .value("prediction", b.low), y: .value("observation", b.low)).foregroundStyle(by: .value("series", "identity")).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            LineMark(x: .value("prediction", b.high), y: .value("observation", b.high)).foregroundStyle(by: .value("series", "identity")).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(payload.points) { p in
                BarMark(x: .value("prediction", p.x), yStart: .value("p10", p.low), yEnd: .value("p90", p.high), width: .fixed(2)).foregroundStyle(Theme.series1.opacity(0.4))
                LineMark(x: .value("prediction", p.x), y: .value("observation", p.y)).foregroundStyle(by: .value("series", "reliability")).lineStyle(StrokeStyle(lineWidth: 1.6, lineJoin: .round))
                PointMark(x: .value("prediction", p.x), y: .value("observation", p.y)).foregroundStyle(Theme.series1).symbolSize(36)
            }
        }
        .chartForegroundStyleScale(["identity": Theme.baseline, "reliability": Theme.series1]).chartLegend(.hidden)
        .chartXAxisLabel(position: .bottom, alignment: .center) { Text("mean forecast").font(.caption2).foregroundStyle(Theme.mutedText) }
        .chartYAxisLabel(position: .leading, alignment: .center) { Text("mean outcome").font(.caption2).foregroundStyle(Theme.mutedText) }
        .standardChartAxes(xCount: 4, yCount: 4, showXGrid: true).frame(minHeight: 180).accessibilityLabel("reliability of the forecast quantiles")
    }
}

// MARK: - Decompose

struct DecomposePanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        if model.table == nil {
            Page { NeedsTableCard(model: model) }
        } else {
            WorkbenchSplit(model: model) {
                setup
            } results: {
                if let series = model.decompositionSeries {
                    SeriesCard(title: L.text("Components", "分解结果"), payload: series, names: series.drawable(["observed", "emi_total", "emi_base", "met_total", "met_base"]), language: L,
                               onPrintFigure: model.availableFigureKinds.contains("decomposition") ? { model.openPrintFigure(kind: "decomposition") } : nil)
                    if let c = model.decompositionComponents { ComponentCards(model: model, payload: c) }
                    ReadingCard(title: L.text("The engine's reading", "引擎的解读"), text: model.decompositionReading, language: L)
                    if let ix = model.decompositionInteractions {
                        Card(L.text("Pairwise interactions", "两两交互"), subtitle: L.text("Main effects and pairwise Grabisch–Roubens indices: each pair's joint effect beyond its two parts.", "主效应与两两 Grabisch–Roubens 指数：每对变量超出各自单独效应的联合作用。")) {
                            PreviewGrid(columns: ix.columns, rows: ix.preview, language: L)
                        } accessory: {
                            HStack(spacing: 6) {
                                PrintFigureButton(model: model, kind: "shapley")
                                finderIcon(ix.source, L.text("Show the interactions table in Finder", "在访达中显示交互表"))
                            }
                        }
                        ReadingCard(title: L.text("The interaction reading", "交互解读"), text: model.decompositionInteractionsReading, language: L)
                    }
                } else {
                    EmptyCard(L.text("No decomposition yet", "还没有分解结果"), symbol: Panel.decompose.symbol, message: L.text("Choose emission or meteorology decomposition on the left, then click Decompose (⌘↩).", "在左侧选择排放或气象因子分解设置，点击「开始分解」（或按 ⌘↩）。"))
                }
            }
        }
    }

    private var setup: some View {
        Card(L.text("Decompose", "因子分解"), subtitle: L.text("Split the target into the part each group of variables explains.", "将目标列拆分为各组变量分别解释的部分。")) {
            SegmentRow(label: L.text("Method", "方法"), help: methodHelp, selection: $model.decomposeMethod, options: [("emission", L.text("Emission", "排放")), ("meteorology", L.text("Meteorology", "气象"))])
            if model.decomposeMethod == "meteorology" {
                SegmentRow(label: L.text("Engine", "引擎"), help: L.text("The Model page's backend fits its own model; Chronos attributes in context, with nothing trained and the checkpoint conditioning on the meteorology.", "“模型”页的后端会自行拟合；Chronos 在上下文中归因，无需训练，由检查点以气象为条件。"),
                           selection: $model.decomposeEngine, options: [("automl", model.usesWorldModel ? L.text("World model", "世界模型") : "AutoML"), ("chronos", "Chronos ICN")])
            }
            if model.decomposeChronos {
                SegmentRow(label: L.text("Estimate", "估计"), help: L.text("Level reports the counterfactual split; paired keeps the observed event by adding the draw-derived weather contrast to the observation.", "Level 给出反事实拆分；paired 将抽样得到的气象反差加到观测上，保留原有事件。"),
                           selection: $model.decomposeEstimate, options: [("level", L.text("Level", "水平")), ("paired", L.text("Paired", "配对"))])
            }
            if model.decomposeNamesPlayers {
                SegmentRow(label: L.text("Attribution", "归因方式"),
                           help: L.text("Sequential fixes the players one at a time and the split depends on their order. Shapley averages each player's effect over every order: 2^k normalisations, exact for at most 10 players. Auto uses Shapley when the group field names any, else sequential.", "顺序法逐个固定参与者，拆分结果依赖顺序。Shapley 对每种顺序平均每个参与者的效应：2^k 次归一化，最多 10 个玩家时精确。自动：分组栏非空时用 Shapley，否则用顺序法。"),
                           selection: $model.decomposeAttribution, options: [("auto", L.text("Auto", "自动")), ("sequential", L.text("Sequential", "顺序")), ("shapley", "Shapley")])
                FormRow(L.text("Groups", "变量分组"), help: L.text("name=column,column; groups separated by semicolons. A covariate in no group is a contribution of its own; list every ticked covariate at most once.", "名称=列,列；组之间用分号分隔。未列入任何组的协变量单独成项；每个已勾选协变量最多出现一次。")) {
                    VStack(alignment: .leading, spacing: 6) {
                        TextField("Wind=ws,u10; Thermo=t2m,rh2m", text: $model.decomposeGroups).textFieldStyle(.roundedBorder).font(.callout.monospaced())
                        HStack(spacing: 6) {
                            Button(L.text("Suggest groups", "建议分组")) { model.suggestDecomposeGroups() }.controlSize(.small)
                            Button(L.text("Each alone", "各自单独")) { model.decomposeGroups = "" }.controlSize(.small)
                        }
                    }
                }
                FormRow(L.text("Pairwise interactions", "两两交互"), help: L.text("Also splits each player's share into a main effect and pairwise Grabisch–Roubens interactions with every other player, from the exact Shapley run: no extra fits.", "同时把每个参与者的份额拆成主效应和与其他参与者的两两 Grabisch–Roubens 交互，复用精确 Shapley 的拟合，不增加计算。")) {
                    ToggleChip(L.text("Pairwise interactions", "两两交互"), isOn: $model.decomposeInteractions)
                }
            }
            ValueRow(label: L.text("Target", "目标"), value: model.target.isEmpty ? "—" : model.target, mono: true)
            ValueRow(label: L.text("Covariates", "协变量"), value: model.covariateList.isEmpty ? "—" : model.covariateList.joined(separator: ", "), mono: true)
            if model.usesWorldModel { ValueRow(label: L.text("Time variables", "时间变量"), value: L.text("Built into the world model", "由世界模型自行构造")) }
            else if model.decomposeChronos { ValueRow(label: L.text("Time variables", "时间变量"), value: L.text("Built into the in-context design", "由上下文内设计自行构造")) }
            else { ValueRow(label: L.text("Time variables", "时间变量"), value: model.timeList.isEmpty ? "—" : model.timeList.joined(separator: ", "), mono: true) }
            if model.decomposeChronos {
                ValueRow(label: L.text("Training", "训练"), value: L.text("Nothing is trained: the Chronos checkpoint attributes in context", "无需训练：由 Chronos 检查点在上下文中归因"))
                ChronosRuntimeRows(model: model)
            } else { ValueRow(label: L.text("Training", "训练"), value: model.fitSettings.summary(L)) }
            if model.decompositionDraws { FormRow(L.text("Resample draws", "重采样次数")) { SamplesStepper(model: model) } }
            Rule()
            ActionRow(title: L.text("Decompose", "开始分解"), hint: hint, running: model.busy, disabled: !model.canDecompose, endEdit: true, task: model.runDecompose)
        }
    }

    private var hint: String {
        if model.busy { return L.text("A job is running", "有任务正在运行") }
        if model.target.isEmpty { return L.text("Choose a target on Model", "请在“模型”页选择目标列") }
        if model.covariateList.isEmpty { return L.text("Choose covariates on Model", "请在“模型”页选择协变量") }
        if model.trainingProblem != nil && !model.decomposeChronos { return L.text("Correct the training settings on Model", "请在“模型”页修正训练参数") }
        if model.decomposeMethod == "emission" && !model.usesWorldModel && model.timeList.isEmpty { return L.text("Tick a time variable on Model", "请在“模型”页勾选时间变量") }
        return model.decomposeGroupsProblem ?? ""
    }

    private var methodHelp: String {
        switch (model.decomposeMethod, model.usesWorldModel) {
        case ("emission", false): L.text("Attributes the signal to one calendar component for each time variable ticked on Model.", "按“模型”页勾选的时间变量，将信号归因到对应的时间成分。")
        case ("emission", true): L.text("Splits the normalised series into the world model's trend, annual, weekly and diurnal components. On a record shorter than a year, read trend and annual together.", "将归一化序列拆分为世界模型的长期趋势、年周期、周变化和日变化。记录不足一年时，趋势与年周期应合并解读。")
        default: model.decomposeChronos
            ? L.text("Attributes the meteorological response in context: future-only weather draws re-read by the Chronos checkpoint, with nothing trained.", "在上下文中归因气象响应：仅干预未来的气象抽样由 Chronos 检查点重读，无需训练。")
            : L.text("Attributes the signal to each meteorological variable.", "将信号归因到各个气象变量。")
        }
    }
}

// MARK: - Trend

struct TrendPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        if let series = model.series {
            WorkbenchSplit(model: model) {
                Card(L.text("Trend test", "趋势检验"), subtitle: L.text("Theil–Sen slope with Mann–Kendall; a block bootstrap when the residuals are autocorrelated.", "Theil–Sen 斜率与 Mann–Kendall 检验；残差自相关时附加分块自助法。")) {
                    SeriesColumnRow(model: model, series: series)
                    ValueRow(label: L.text("File", "文件"), value: (series.path as NSString).lastPathComponent, mono: true)
                    Rule()
                    MenuRow(label: L.text("Seasonal period", "季节周期"), help: L.text("Sen's seasonal test pairs by calendar slot (hour 14 with hour 14). Auto reads the record's step; 24, 7 and 12 are options for hourly, daily and monthly records.", "Sen 季节检验按日历时段配对（14 时与 14 时）。自动会从记录步长判断；24、7、12 分别适用于逐时、逐日、逐月记录。"),
                            selection: $model.trendSeasonal, options: [("auto", L.text("Auto", "自动")), ("none", L.text("None", "无")), ("24", "24"), ("7", "7"), ("12", "12")], width: 160)
                    StepperRow(label: L.text("Segments", "分段"), value: $model.trendSegments, range: 1...4, help: L.text("2 or more runs a segmented fit: where the trend breaks, if it does", "2 及以上运行分段拟合：趋势在哪里发生断点"))
                    StepperRow(label: L.text("Bootstrap replicates", "自助重复次数"), value: $model.trendBootstrap, range: 100...20000, step: 100)
                    SegmentRow(label: L.text("Aggregation", "聚合"), help: L.text("Monthly means are the scale a 12-point block bootstrap is written for", "月均是 12 点分块自助法对应的尺度"),
                               selection: $model.trendAggregate, options: [("none", L.text("None", "无")), ("monthly", L.text("Monthly", "月均"))])
                    SegmentRow(label: L.text("Bootstrap scheme", "自助方案"), selection: $model.trendScheme, options: [("moving", L.text("Moving blocks", "移动块")), ("residual", L.text("Residuals", "残差"))])
                    SegmentRow(label: L.text("Replicate slope", "重复斜率"), selection: $model.trendEstimator, options: [("ols", "OLS"), ("theil-sen", "Theil–Sen")])
                    StepperRow(label: L.text("Block length", "块长"), value: $model.trendBlock, range: 0...1000, unit: model.trendBlock == 0 ? L.text("auto", "自动") : L.text("points", "点"))
                    StepperRow(label: L.text("Seed", "种子"), value: $model.trendSeed, range: 0...1_000_000, unit: model.trendSeed == 0 ? L.text("engine default", "引擎默认") : L.text("seed", "种子"),
                               help: L.text("The bootstrap's random seed; zero keeps the engine's own. The segmented fit uses it too.", "自助法的随机种子；零表示沿用引擎默认。分段拟合也使用它。"))
                    Rule()
                    ActionRow(title: model.trendSegments > 1 ? L.text("Find trend breaks", "查找趋势断点") : L.text("Run the trend test", "运行趋势检验"),
                              symbol: "chart.line.uptrend.xyaxis", disabled: model.busy, task: model.runTrend)
                }.onAppear { model.ensureSeriesColumn() }
            } results: {
                if let n = model.trendResult {
                    Card(L.text("Result", "结果"), subtitle: n.column) {
                        TileGrid(minimum: 155) {
                            StatTile(label: L.text("Slope per year", "年斜率"), value: fmtVal(n.slopePerYear, "%.4g"), detail: "Theil–Sen")
                            StatTile(label: L.text("p-value", "p 值"), value: fmtVal(n.pValue, "%.4g"), detail: "Mann–Kendall")
                            StatTile(label: L.text("95 % interval per year", "年斜率 95% 区间"), value: n.low.flatMap { lo in n.high.map { "\(fmtVal(lo, "%.4g")) … \(fmtVal($0, "%.4g"))" } } ?? "—",
                                     detail: n.bootstrapped ? L.text("Block bootstrap", "分块自助法") : "Theil–Sen")
                            StatTile(label: L.text("Autocorrelated residuals", "残差自相关"), value: n.autocorrelated ? L.text("Yes", "是") : L.text("No", "否"))
                        }
                    }
                    if !model.trendBreaks.isEmpty { breaks }
                    ReadingCard(title: L.text("Full result", "完整结果"), text: model.trendText, language: L)
                } else {
                    EmptyCard(L.text("No trend test yet", "尚未运行趋势检验"), symbol: Panel.trend.symbol,
                              message: L.text("Adjust seasonal pairing, segments and bootstrap options on the left, then run the trend test (⌘↩).", "在左侧设置季节配对、分段与自助法参数，点击「运行趋势检验」（或按 ⌘↩）。"))
                }
            }
        } else {
            Page { NeedsSeriesCard(model: model) }
        }
    }

    private var breaks: some View {
        Card(L.text("Segments", "分段结果"),
             subtitle: model.trendBreaksSignificant ? L.text("\(model.trendBreaks.count) regimes · break at \(String(model.trendBreakAt.prefix(10)))", "\(model.trendBreaks.count) 个阶段 · 断点 \(String(model.trendBreakAt.prefix(10)))")
                : L.text("No break claimed: the record is one regime", "未判定断点：整段视为一个阶段")) {
            if let p = model.trendBreaksP { ValueRow(label: L.text("p of the searched split", "搜索断点的 p 值"), value: String(format: "%.4g", p), mono: true) }
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 5) {
                GridRow { ForEach([L.text("Segment", "阶段"), L.text("Years per year", "年斜率"), L.text("95 % interval", "95% 区间")], id: \.self) { Text($0).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText).gridColumnAlignment(.trailing) } }
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(model.trendBreaks) { seg in
                    GridRow {
                        Text(seg.text).font(.callout.monospaced())
                        Text(fmtVal(seg.slopePerYear, "%.4g")).font(.callout.monospacedDigit())
                        Text(String(format: "%.4g … %.4g", seg.ciLow, seg.ciHigh)).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
            }.padding(12).frame(maxWidth: .infinity, alignment: .leading).well()
        }
    }
}

// MARK: - Events

struct EventsPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    private var jepaReady: Bool { model.tablePath != nil && !model.target.isEmpty && !model.covariateList.isEmpty }
    var body: some View {
        WorkbenchSplit(model: model) {
            Card(L.text("Anomalous episodes", "异常时段"), subtitle: L.text("Flag episodes in the normalised series; written to events.csv.", "在归一化序列上标记异常时段，写入 events.csv。")) {
                if let series = model.series { SeriesColumnRow(model: model, series: series) }
                MenuRow(label: L.text("Method", "方法"), selection: $model.eventsMethod,
                        options: [("iqr", "IQR"), ("isolation", L.text("Isolation forest", "孤立森林")), ("stl_residual", L.text("STL residual", "STL 残差")), ("chronos", "Chronos"), ("jepa", "JEPA")], width: 260)
                Caption(methodHelp, muted: true)
                Rule()
                if model.eventsMethod == "chronos" {
                    DecimalRow(label: L.text("Tail level", "尾部水平"), value: $model.eventsAlpha, unit: L.text("two-sided", "双侧"))
                    covSummary(L.text("None: the forecast is unconditional", "无：预测为无条件"))
                    SegmentRow(label: L.text("Direction", "方向"), selection: $model.eventsDirection, options: [("both", L.text("Both", "双侧")), ("high", L.text("High", "偏高")), ("low", L.text("Low", "偏低"))])
                    FormRow(L.text("Window", "窗口"), help: L.text("Context and forecast lengths in hours; 0 uses the Chronos card's setting.", "以小时计的历史与预测长度；0 表示沿用 Chronos 卡片的设置。")) {
                        Flow(spacing: 8) {
                            DialStepper(label: L.text("Context", "历史"), value: $model.eventsContextLength, range: 0...8192, step: 128)
                            DialStepper(label: L.text("Forecast", "预测"), value: $model.eventsPredictionLength, range: 0...2048, step: 24)
                        }
                    }
                    FormRow(L.text("Conformal", "保形校正"), help: L.text("Adaptive Conformal Inference widens the interval as the record drifts, so a regime change does not flag every hour.", "自适应保形推断会随记录漂移放宽区间，避免体制变化后每小时都被标记。")) {
                        ToggleChip("--adaptive", isOn: $model.eventsAdaptive, help: L.text("Enable causal adaptive conformal inference", "启用因果自适应保形推断"))
                    }
                } else if model.eventsMethod == "jepa" {
                    covSummary(L.text("None: tick the weather on the Model page", "无：请在“模型”页勾选气象变量"))
                    DecimalRow(label: L.text("Threshold k", "阈值 k"), value: $model.eventsK, unit: L.text("z-score of the latent innovation", "潜空间新息的 z 分数"))
                } else {
                    DecimalRow(label: L.text("Threshold k", "阈值 k"), value: $model.eventsK, unit: L.text("median ± k × the method's spread", "中位数 ± k × 该方法的离散度"))
                }
                StepperRow(label: L.text("Minimum length", "最短长度"), value: $model.eventsMinLength, range: 1...168, unit: L.text("rows", "行"))
                ValueRow(label: L.text("Input", "输入"), value: (model.eventsMethod == "jepa" ? model.tablePath : model.normalisedPath).map { ($0 as NSString).lastPathComponent } ?? "—", mono: true)
                Rule()
                let ready = model.eventsMethod == "jepa" ? jepaReady : model.normalisedPath != nil
                ActionRow(title: L.text("Find events", "查找事件"), symbol: "exclamationmark.magnifyingglass",
                          hint: ready ? "" : (model.eventsMethod == "jepa" ? L.text("Open a table and tick a target and weather covariates first", "请先打开表格，并在“模型”页选择目标和气象协变量") : L.text("Normalise or open a result CSV first", "请先运行归一化或打开结果 CSV")),
                          running: model.busy, disabled: !ready || model.busy, task: model.runEvents)
            }
        } results: {
            if let scores = model.eventScoreSeries {
                SeriesCard(title: L.text("Score strip", "分数条"), payload: scores, names: scores.columns["threshold"] != nil ? ["score", "threshold"] : ["score"],
                           language: L, context: [], dashed: ["threshold"], detail: L.text("Per-timestamp anomaly score · the dashed line is the threshold k", "每个时刻的异常分数 · 虚线为阈值 k"),
                           onPrintFigure: model.availableFigureKinds.contains("jepa-anomalies") ? { model.openPrintFigure(kind: "jepa-anomalies") } : nil)
            }
            if let ev = model.eventsTable {
                Card(L.text("Episodes", "事件列表"), subtitle: ev.rows > ev.preview.count ? L.text("\(ev.rows.formatted()) found · first \(ev.preview.count) shown", "共 \(ev.rows.formatted()) 个，显示前 \(ev.preview.count) 个") : L.text("\(ev.rows.formatted()) found", "共 \(ev.rows.formatted()) 个")) {
                    if ev.preview.isEmpty { Text(L.text("No episode crossed the threshold.", "没有时段超过阈值。")).foregroundStyle(.secondary) } else { PreviewGrid(columns: ev.columns, rows: ev.preview, language: L) }
                } accessory: { finderIcon(ev.source, L.text("Show events.csv in Finder", "在访达中显示 events.csv")) }
            } else if (model.eventsMethod == "jepa" ? model.tablePath : model.normalisedPath) == nil {
                NeedsSeriesCard(model: model)
            } else if model.eventScoreSeries == nil {
                EmptyCard(L.text("No events run yet", "尚未运行事件识别"), symbol: Panel.events.symbol,
                          message: L.text("Configure method and threshold k on the left, then click Find events (⌘↩).", "在左侧选择检测方法与阈值 k，点击「查找事件」（或按 ⌘↩）。"))
            }
            ReadingCard(title: L.text("The engine's reading", "引擎的解读"), text: model.eventsReading, language: L)
        }
    }

    private func covSummary(_ empty: String) -> some View {
        FormRow(L.text("Covariates", "协变量")) {
            Text(model.covariateList.isEmpty ? empty : model.covariateList.joined(separator: ", ")).font(.callout.monospaced()).foregroundStyle(.secondary).lineLimit(2)
        }
    }

    private var methodHelp: String {
        switch model.eventsMethod {
        case "isolation": L.text("A random forest isolates short runs that differ from the rest; k scales the score threshold.", "随机森林隔离与整体不同的短时段；k 缩放得分阈值。")
        case "stl_residual": L.text("Removes the seasonal and trend components, then flags rows whose residual exceeds k robust standard deviations.", "去除季节与趋势分量，标记残差超过 k 倍稳健标准差的时刻。")
        case "chronos": L.text("Chronos forecasts each hour from the past with the ticked covariates, and flags where the series falls outside the alpha interval — a conditional, not a raw, anomaly.", "Chronos 结合所选协变量由过去预测每一小时，序列落在 alpha 区间之外时标记——这是条件异常，而非原始异常。")
        case "jepa": L.text("An action-conditioned latent model of the target and its weather; a row scores high where the meteorology does not explain the outcome. Scored in-sample on the working table, so it needs the table, a target and ticked covariates.", "目标与气象的动作条件潜模型；气象解释不了结果的行得分高。在工作表格上做样本内打分，因此需要表格、目标与勾选的气象协变量。")
        default: L.text("Rows farther than k interquartile ranges from the median; the simplest rule, and blind to weather.", "距中位数超过 k 倍四分位距的时刻；最简单的规则，不考虑天气。")
        }
    }
}

// MARK: - Run-archive steps

struct RunArchiveCard<Detail: View>: View {
    @Bindable var model: AppModel
    let title, subtitle, action: String; var symbol = "play.fill", draws = false, unavailable = ""
    let run: @MainActor () async -> Void
    @ViewBuilder var detail: () -> Detail
    @State private var running = false
    var body: some View {
        let L = model.language
        Card(title, subtitle: subtitle) {
            FormRow(L.text("Run archive", "运行档案")) {
                HStack(spacing: 8) {
                    FilePickRow(language: L, path: model.runArchive, placeholder: "run.joblib") { if let p = chooseFile([.data]) { model.chooseRun(p) } }
                    if let latest = model.latestRun, latest != model.runArchive {
                        Button { model.chooseRun(latest) } label: { Label(L.text("Use the latest run", "使用最近一次运行"), systemImage: "clock.arrow.circlepath") }.help(latest)
                    }
                }
            }
            if !unavailable.isEmpty { Notice(L.text("Not available for this archive", "此运行档案暂不支持"), message: unavailable, tone: .warning) }
            else if draws { FormRow(L.text("Resample draws", "重采样次数")) { SamplesStepper(model: model) } }
            detail()
            Rule()
            ActionRow(title: action, symbol: symbol, hint: model.runArchive == nil ? L.text("Choose the archive a training run wrote", "选择训练运行写出的档案") : "",
                      running: running, disabled: model.runArchive == nil || running || !unavailable.isEmpty) {
                running = true; endEditing(); Task { await run(); running = false }
            }
        }
    }
}

struct RollingPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        WorkbenchSplit(model: model) {
            Card(L.text("Windows", "窗口"), subtitle: L.text("Each window is resampled from its own period.", "每个窗口只从自身时段重采样。")) {
                Flow(spacing: 12) {
                    dayStepper(L.text("Window", "窗口"), $model.rollingWindowDays, 2...365)
                    dayStepper(L.text("Step", "步长"), $model.rollingStepDays, 1...30)
                }
            }
            RunArchiveCard(model: model, title: L.text("Rolling normalisation", "滚动归一化"),
                           subtitle: L.text("The run's model applied window by window.", "用本次运行的模型逐窗口归一化。"),
                           action: L.text("Run the rolling normalisation", "运行滚动归一化"), run: model.runRolling) {
                StepperRow(label: L.text("Resample draws", "重采样次数"), value: $model.rollingSamples, range: 5...1000, step: 5, help: L.text("How many resampled copies each window's estimate averages over.", "每个窗口的估计平均了多少个重采样副本。"))
                StepperRow(label: L.text("Cores", "并行核数"), value: $model.rollingCores, range: 0...64, help: L.text("Window fits run in parallel on this many cores; 0 leaves it to the engine.", "以该核数并行拟合各窗口；0 由引擎决定。"))
            }
            multiscaleControls
        } results: {
            if let s = model.rollingSeries {
                SeriesCard(title: L.text("Rolling mean", "滚动均值"), payload: s, names: s.drawable(["observed", "rolling_mean"], limit: 2), language: L, detail: L.text("mean of \(s.windowCount) windows", "\(s.windowCount) 个窗口的均值"))
            }
            if let series = model.multiscaleSeries {
                multiscaleResults(series)
            }
            if model.rollingSeries == nil && model.multiscaleSeries == nil {
                EmptyCard(L.text("No rolling or multi-scale result yet", "尚未运行滚动或多尺度分析"), symbol: Panel.rolling.symbol,
                          message: L.text("Configure window width, step and multi-scale bands on the left, then run (⌘↩).", "在左侧设置窗口长度、步长或多尺度频带，点击运行（或按 ⌘↩）。"))
            }
        }
    }

    private var multiscaleControls: some View {
        Card(L.text("Multi-scale decomposition", "多尺度分解"),
             subtitle: L.text("Isolate fast / meso / slow weather residuals against Y_∞.", "以全记录归一化 Y_∞ 为基线分离快/中/慢时间尺度残差。")) {
            Flow(spacing: 10) {
                dayStepper(L.text("Fast", "快"), $model.multiscaleFastDays, 1...3650)
                dayStepper(L.text("Meso", "中"), $model.multiscaleMesoDays, 1...3650)
                dayStepper(L.text("Slow", "慢"), $model.multiscaleSlowDays, 1...3650)
                HStack(spacing: 6) { Text(L.text("Samples", "样本数")).foregroundStyle(.secondary); NumberStepper(label: L.text("Samples", "样本数"), value: $model.multiscaleSamples, range: 1...2000, step: 10) }
            }
            Rule()
            ActionRow(title: L.text("Decompose the scales", "分解尺度"), symbol: "chart.bar.xaxis",
                      hint: model.runArchive == nil ? L.text("Choose the run archive a training run wrote", "选择训练运行写出的档案") : (model.normalisedPath == nil ? L.text("Normalise first: Y_∞ is the baseline", "请先归一化：Y_∞ 是基线") : (model.busy ? L.text("A job is running", "有任务正在运行") : "")),
                      running: model.busy, disabled: model.runArchive == nil || model.normalisedPath == nil || model.busy, task: model.runMultiscale)
        }
    }

    private func multiscaleResults(_ series: SeriesPayload) -> some View {
        VStack(alignment: .leading, spacing: Theme.gap) {
            if let dom = model.multiscaleDominant, let band = model.multiscaleBands.first(where: { $0.key == dom }) {
                let bname = dom == "D_fast" ? L.text("fast (sub-monthly)", "快（月内）") : dom == "D_meso" ? L.text("meso (intra-seasonal)", "中（季内）") : dom == "D_slow" ? L.text("slow (non-stationarity)", "慢（非平稳）") : dom
                Notice(L.text("Dominant residual timescale: \(bname)", "主导残差尺度：\(bname)"),
                       message: L.text("σ = \(String(format: "%.3g", band.sigma)) over the band's residual. The largest band is where the model's weather response is least adequate.", "该带残差 σ = \(String(format: "%.3g", band.sigma))。σ 最大的尺度正是模型天气响应最不足的地方。"), tone: .warning)
            }
            if !model.multiscaleNotes.isEmpty { Card(L.text("Scale notes", "尺度诊断")) { Text(model.multiscaleNotes.joined(separator: "\n")).font(.callout).foregroundStyle(.secondary) } }
            SeriesCard(title: L.text("Scale family and differences", "尺度族与差分"), payload: series, names: series.drawable(["Y_fast", "Y_meso", "Y_slow", "Y_inf", "D_fast", "D_meso", "D_slow"]), language: L)
        }
    }

    private func dayStepper(_ label: String, _ val: Binding<Int>, _ range: ClosedRange<Int>) -> some View {
        HStack(spacing: 8) { Text(label).foregroundStyle(.secondary); NumberStepper(label: label, value: val, range: range); Caption(L.text("days", "天")) }
    }
}

struct PDPPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        WorkbenchSplit(model: model) {
            RunArchiveCard(model: model, title: L.text("Partial dependence", "部分依赖"),
                           subtitle: L.text("What the model predicts as one covariate is moved, the others held as they are.", "其他协变量保持原样时，模型随某一个协变量变化给出的预测。"),
                           action: model.pdpKind == "ale" ? L.text("Compute ALE", "计算 ALE") : L.text("Compute partial dependence", "计算部分依赖"), run: model.runPDP) {
                TextRow(label: L.text("Variables", "变量"), placeholder: L.text("Every model covariate", "全部模型协变量"), text: $model.pdpVariables,
                        help: L.text("Comma-separated; empty runs every covariate the model was trained on.", "逗号分隔；留空则对模型训练用到的全部协变量计算。"), mono: true, width: 320)
                SegmentRow(label: L.text("Curves", "曲线"),
                           help: L.text("Partial dependence moves one covariate and averages over the rows. ALE integrates local changes within quantile bins, so correlated covariates (temperature and boundary-layer height, say) are evaluated on-manifold instead of extrapolated.", "偏依赖移动单个协变量并在各行上平均；ALE 在分位箱内积分局部变化，使相关协变量（如温度与边界层高度）在流形内取值而非外推。"),
                           selection: $model.pdpKind, options: [("pdp", L.text("Partial dependence", "偏依赖")), ("ale", "ALE")])
                if model.pdpKind == "ale" { StepperRow(label: L.text("Bins", "分位箱"), value: $model.pdpBins, range: 5...100, step: 5) }
                else { StepperRow(label: L.text("Grid points", "网格点数"), value: $model.pdpGridPoints, range: 5...200, step: 5) }
            }
            chronosPDPCard
            chronosAttentionCard
        } results: {
            if !model.pdpCurves.isEmpty {
                Card(L.text("Response by variable", "各变量的响应"), subtitle: L.text("Line: mean prediction. Band: one standard deviation across rows. The panels share one y axis.", "线：平均预测；阴影：各行之间的一个标准差。各图共用同一纵轴。")) {
                    PDPGrid(curves: model.pdpCurves, language: L)
                } accessory: {
                    HStack(spacing: 6) {
                        PrintFigureButton(model: model, kind: "pdp")
                        if let p = model.pdpPath { PathChip(path: p, revealLabel: L.text("Show in Finder", "在访达中显示")) }
                    }
                }
            }
            if !model.chronosPDPCurves.isEmpty {
                Card(L.text("Chronos in-context dependence", "Chronos 上下文内依赖曲线")) {
                    TileGrid(minimum: 140) {
                        StatTile(label: L.text("Variables", "变量数"), value: "\(model.chronosPDPVariablesDone.count)")
                        StatTile(label: L.text("Grid points", "网格点"), value: model.chronosPDPRows.formatted())
                        StatTile(label: L.text("Origins", "起点"), value: "\(model.chronosPDPAnchorsUsed)")
                    }
                    PDPGrid(curves: model.chronosPDPCurves, language: L)
                    if let p = model.chronosPDPPath { PathChip(path: p) }
                } accessory: {
                    PrintFigureButton(model: model, kind: "chronos-pdp")
                }
            }
            if !model.attentionGroups.isEmpty {
                Card(L.text("Chronos attention share", "Chronos 注意力分配"), subtitle: L.text("Origin \(model.attentionAnchorUsed)", "起点 \(model.attentionAnchorUsed)")) {
                    TileGrid(minimum: 140) {
                        StatTile(label: L.text("Target self", "目标自身"), value: fmtVal(model.attentionTargetShare, "%.1f %%", scale: 100))
                        StatTile(label: L.text("Covariates", "协变量"), value: fmtVal(model.attentionCovariateShare, "%.1f %%", scale: 100))
                        StatTile(label: L.text("Layers", "层数"), value: "\(model.attentionNLayers)")
                        StatTile(label: L.text("Patches", "片段"), value: "\(model.attentionContextPatches)/\(model.attentionOutputPatches)")
                    }
                    ForEach(model.attentionGroups.prefix(12)) { g in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 8) {
                                Text(g.variable).font(.caption.monospaced()); Text(g.role).font(.caption).foregroundStyle(Theme.mutedText)
                                Spacer(minLength: 0); Text(fmtVal(g.share, "%.1f %%", scale: 100)).font(.caption.monospacedDigit())
                            }
                            ShareBar(fraction: g.share)
                        }
                    }
                    if let s = model.attentionTimeSeries {
                        Text(L.text("Attention by context patch", "按上下文片段的注意力")).font(.caption.weight(.semibold))
                        SeriesChart(payload: s, names: s.drawable(["share"], limit: 1), language: L, context: [])
                    }
                    if let p = model.attentionTimePath { PathChip(path: p) }
                } accessory: {
                    PrintFigureButton(model: model, kind: "attention")
                }
            }
            if model.pdpCurves.isEmpty && model.chronosPDPCurves.isEmpty && model.attentionGroups.isEmpty {
                EmptyCard(L.text("No response curves yet", "尚未计算响应曲线"), symbol: Panel.pdp.symbol,
                          message: L.text("Pick a trained run archive and PDP or ALE on the left, then compute (⌘↩).", "在左侧选择训练档案并切换偏依赖或 ALE，点击计算（或按 ⌘↩）。"))
            }
        }
    }

    private var chronosPDPCard: some View {
        Card(L.text("Chronos in-context dependence", "Chronos 上下文内依赖"),
             subtitle: L.text("Move one covariate across its quantile range at forecast origins.", "在多个预测起点沿分位区间移动单个协变量。")) {
            TextRow(label: L.text("Variables", "变量"), placeholder: L.text("Every met covariate", "全部气象协变量"), text: $model.chronosPDPVars,
                    help: L.text("Comma-separated; empty moves every meteorological covariate the model sees.", "逗号分隔；留空则移动模型看到的全部气象协变量。"), mono: true, width: 320)
            FormRow(L.text("Origins, grid, horizon", "起点、网格、步长"), help: L.text("Origins, grid points, and forecast horizon (0 = model default).", "预测起点数、网格点数与步长（0 = 模型默认）。")) {
                Flow(spacing: 8) {
                    DialStepper(label: L.text("origins", "起点"), value: $model.chronosPDPAnchors, range: 1...32)
                    DialStepper(label: L.text("grid", "网格"), value: $model.chronosPDPGrid, range: 5...100, step: 5)
                    DialStepper(label: L.text("horizon", "步长"), value: $model.chronosPDPHorizon, range: 0...720, step: 6)
                }
            }
            FormRow(L.text("Range, past only", "区间、仅历史"), help: L.text("LO,HI quantiles and past-only covariates.", "分位区间 LO,HI 与仅历史协变量。")) {
                VStack(alignment: .leading, spacing: 6) {
                    TextField("0.01,0.99", text: $model.chronosPDPRange).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 120)
                    TextField(L.text("Past-only covariates", "仅历史协变量"), text: $model.chronosPDPPastOnly).textFieldStyle(.roundedBorder).font(.callout.monospaced())
                }
            }
            ActionRow(title: L.text("Read the in-context dependence", "读取上下文内依赖"), symbol: "chart.xyaxis.line",
                      hint: model.chronosPDPParams() == nil ? L.text("Open a table and name a target on the Model page", "请先打开表格并在模型页指定目标") : "",
                      running: model.busy, disabled: model.chronosPDPParams() == nil || model.busy, task: model.runChronosPDP)
        }
    }

    private var chronosAttentionCard: some View {
        Card(L.text("Chronos attention", "Chronos 注意力"),
             subtitle: L.text("Share of forecast-patch attention across target, covariates, and context.", "目标预测片段在目标、协变量与历史上下文上的注意力占比。")) {
            FormRow(L.text("Origin, horizon, layers", "起点、步长、层"), help: L.text("Forecast origin, horizon, and transformer layer indices.", "预测起点、步长与 Transformer 层号。")) {
                Flow(spacing: 8) {
                    TextField(L.text("Last rows", "最后若干行"), text: $model.attentionAnchor).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(width: 120)
                    DialStepper(label: L.text("horizon", "步长"), value: $model.attentionHorizon, range: 0...720, step: 6)
                    TextField("all", text: $model.attentionLayers).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(width: 72)
                }
            }
            TextRow(label: L.text("Past only", "仅历史"), placeholder: L.text("Past-only covariates", "仅历史协变量"), text: $model.attentionPastOnly,
                    help: L.text("Comma-separated covariates the forecast never sees.", "逗号分隔、预测阶段看不到的协变量。"), mono: true, width: 260)
            ActionRow(title: L.text("Read the attention", "读取注意力"), symbol: "eye",
                      hint: model.chronosAttentionParams() == nil ? L.text("Open a table and name a target on the Model page", "请先打开表格并在模型页指定目标") : "",
                      running: model.busy, disabled: model.chronosAttentionParams() == nil || model.busy, task: model.runChronosAttention)
        }
    }
}

struct UncertaintyPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        WorkbenchSplit(model: model) {
            RunArchiveCard(model: model, title: L.text("Uncertainty", "不确定性"),
                           subtitle: L.text("How much of the estimate's spread is the resampling, how much the model form, and how much their interaction.", "估计值的不确定性中有多少来自重采样、多少来自模型形式、多少来自两者交互。"),
                           action: L.text("Decompose the uncertainty", "分解不确定性"), symbol: "square.stack.3d.up", draws: true,
                           unavailable: model.uncertaintyUnavailable ? L.text("Uncertainty compares tree models with one another. Train a LightGBM or FLAML model for it.", "不确定性分析需要在多个树模型之间比较。请改用 LightGBM 或 FLAML 训练模型。") : "",
                           run: model.runUncertainty) {
                StepperRow(label: L.text("Ensemble members", "集成成员数"), value: $model.uncertaintyModels, range: 1...20, help: L.text("Each member is trained on its own seed, so the members differ in form.", "每个成员用不同随机种子训练，因此成员之间在模型形式上不同。"))
                SegmentRow(label: L.text("Member backend", "成员后端"), selection: $model.uncertaintyBackend, options: [("lightgbm", "LightGBM"), ("flaml", "FLAML")])
                TextRow(label: L.text("Resample variables", "重采样变量"), placeholder: "ws, temp, RH", text: $model.uncertaintyResample,
                        help: L.text("Comma-separated covariates the weather draws resample; empty takes every non-calendar covariate, as normalise does.", "逗号分隔的参与天气重采样的协变量；留空则沿用 normalise 的做法，取全部非日历协变量。"), width: 260)
                FormRow(L.text("Seed", "种子"), help: L.text("Zero keeps the engine's seed; all ensemble members share it so only the model form varies.", "零表示沿用引擎默认；所有集成成员共享该种子，因此只有模型形式在变化。")) {
                    Flow(spacing: 8) {
                        NumberStepper(label: L.text("Seed", "种子"), value: $model.uncertaintySeed, range: 0...1_000_000)
                        NumberStepper(label: L.text("Cores", "核数"), value: $model.uncertaintyCores, range: 0...64)
                        Caption(model.uncertaintyCores == 0 ? L.text("1 core", "1 核") : L.text("cores", "核"))
                    }
                }
                TextRow(label: L.text("Member settings", "成员设置"), placeholder: "{\"n_trials\": 6}", text: $model.uncertaintyModelConfig,
                        help: L.text("A JSON object of backend settings for each member, e.g. {\"n_trials\": 6}; empty keeps the engine's short search.", "每个成员的后端设置 JSON 对象，例如 {\"n_trials\": 6}；留空沿用引擎的短搜索。"), mono: true, width: 320)
            }
        } results: {
            if !model.uncertaintyText.isEmpty {
                ReadingCard(title: L.text("Summary", "汇总"), text: model.uncertaintyText, language: L)
            } else {
                EmptyCard(L.text("No uncertainty decomposition yet", "尚未运行不确定性分解"), symbol: Panel.uncertainty.symbol,
                          message: L.text("Choose ensemble size and resampling settings on the left, then run (⌘↩).", "在左侧设置集成成员数与重采样参数，点击分解不确定性（或按 ⌘↩）。"))
            }
        }
    }
}

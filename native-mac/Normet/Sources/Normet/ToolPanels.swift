import SwiftUI
import UniformTypeIdentifiers

// MARK: - Benchmarks

/// The generator's families, with what each one tests.
enum BenchmarkFamily {
    static let all: [(key: String, en: String, zh: String)] = [
        ("F1_additive", "Additive", "加性"),
        ("F2_multiplicative", "Multiplicative", "乘性"),
        ("F3_titration", "Titration", "滴定"),
        ("F4_nonstationary", "Non-stationary", "非平稳"),
        ("F5_transport", "Transport", "传输"),
        ("F6_interaction_dial", "Interaction dial", "交互强度"),
    ]
}

struct BenchmarkPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Synthetic benchmark", "合成基准"),
                subtitle: language.text(
                    "A record whose emission trajectory is known exactly: normalise it, then read how much of the event survived.",
                    "一条排放轨迹已知的记录：对它做归一化，再看事件有多少被保留下来。")
            ) {
                FormRow(language.text("Family", "族")) {
                    Picker(language.text("Family", "族"), selection: $model.benchFamily) {
                        ForEach(BenchmarkFamily.all, id: \.key) { family in
                            Text("\(family.key.prefix(2)) · \(language.text(family.en, family.zh))")
                                .tag(family.key)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 280)
                }
                FormRow(language.text("Length", "长度")) {
                    Stepper(
                        "\(model.benchDays) \(language.text("days", "天"))",
                        value: $model.benchDays, in: 30...3650, step: 30
                    )
                    .monospacedDigit()
                }
                FormRow(
                    language.text("Record", "记录"),
                    help: language.text(
                        "The generated record's first day and sampling frequency; empty and hourly keep the generator's 2023-01-01 hourly record.",
                        "生成记录的首日与采样频率；留空与逐时表示沿用生成器的 2023-01-01 逐时记录。")
                ) {
                    HStack(spacing: 10) {
                        TextField(
                            "2023-01-01", text: $model.benchStartDate
                        )
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 120)
                        Segments(
                            label: language.text("Frequency", "频率"),
                            selection: $model.benchFrequency,
                            options: [
                                ("h", language.text("hourly", "逐时")),
                                ("30min", "30 min"), ("15min", "15 min"),
                                ("D", language.text("daily", "逐日")),
                            ])
                    }
                }
                if model.benchFamily.hasPrefix("F6") {
                    FormRow(
                        language.text("Interaction strength", "交互强度"),
                        help: language.text(
                            "0 keeps the weather effect separable, 1 makes it strongly interacting (default 0.5).",
                            "0 表示天气效应可分离，1 表示强交互（默认 0.5）。")
                    ) {
                        DecimalField(
                            label: language.text("Interaction strength", "交互强度"),
                            value: $model.benchLambda)
                    }
                    FormRow(
                        language.text("Floor clip quantile", "地板截断分位"),
                        help: language.text(
                            "Concentrations are clipped at this quantile; 0 leaves them unclipped.",
                            "浓度在该分位处截断；0 表示不截断。")
                    ) {
                        DecimalField(
                            label: language.text("Floor clip quantile", "地板截断分位"),
                            value: $model.benchFloorQuantile)
                    }
                }
                FormRow(
                    language.text("Event", "事件"),
                    help: language.text(
                        "When the emission step starts, how long it lasts and how far it falls; 0 keeps the family's own event.",
                        "排放阶跃的起始日、持续天数与下降幅度；0 表示沿用该族自带的设置。")
                ) {
                    HStack(spacing: 14) {
                        dial(
                            language.text("Start, day", "起始，天"), $model.benchEventStartDay,
                            0...3650, 10)
                        dial(
                            language.text("Duration, days", "持续，天"),
                            $model.benchEventDurationDays, 0...730, 7)
                        HStack(spacing: 6) {
                            DecimalField(
                                label: language.text("Reduction, percent", "降幅，百分数"),
                                value: $model.benchEventReductionPct)
                            Text(language.text("reduction, %", "降幅，%"))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                FormRow(
                    language.text("Trend, noise, seed", "趋势、噪声、种子"),
                    help: language.text(
                        "Percent per year (negative for a decline), the weather-driven noise scale, and the generator seed; leave at zero for the engine's defaults.",
                        "每年百分比（负值为下降）、天气驱动的噪声尺度，以及生成器种子；留 0 使用引擎默认值。")
                ) {
                    HStack(spacing: 14) {
                        HStack(spacing: 6) {
                            DecimalField(
                                label: language.text("Trend, percent per year", "趋势，百分每年"),
                                value: $model.benchTrendPct)
                            Text("%/y").font(.caption).foregroundStyle(.secondary)
                        }
                        HStack(spacing: 6) {
                            Text(language.text("Noise", "噪声")).font(.caption)
                                .foregroundStyle(.secondary)
                            DecimalField(
                                label: language.text("Noise standard deviation", "噪声标准差"),
                                value: $model.benchNoiseSD)
                        }
                        dial(language.text("Seed", "种子"), $model.benchSeed, 0...999_999, 1)
                    }
                }
                Rule()
                ActionRow(
                    title: language.text("Generate the benchmark", "生成基准"),
                    symbol: Panel.benchmark.symbol,
                    running: model.busy, disabled: model.busy
                ) {
                    Task { await model.runBenchmark() }
                }
                FormRow(
                    language.text("Null control", "零假设对照"),
                    help: language.text(
                        "Also score a randomly shuffled copy: an honest score sits near zero R².",
                        "同时对随机打乱的副本打分：可信的结果 R² 应接近零。")
                ) {
                    ToggleChip(
                        text: "--shuffle-control", on: model.benchShuffle,
                        help: language.text(
                            "Score the shuffled null alongside the real series",
                            "在真实序列之外同时给置换零假设打分")
                    ) {
                        model.benchShuffle.toggle()
                    }
                }
                Rule()
                ActionRow(
                    title: language.text("Score the normalisation", "为归一化结果打分"),
                    symbol: "checkmark.seal",
                    hint: model.normalisedPath == nil
                        ? language.text(
                            "Normalise the generated record first, then score it here",
                            "请先对生成的记录做归一化，再在此打分")
                        : language.text(
                            "Compares the normalised column with the known emission trajectory",
                            "把归一化列与已知排放轨迹对比"),
                    running: model.busy,
                    disabled: model.normalisedPath == nil || model.busy
                ) {
                    Task { await model.runBenchmarkScore() }
                }
            }
            if let scores = model.benchmarkScores {
                Card(
                    language.text("Against the known truth", "对照已知真值"),
                    subtitle: language.text(
                        "\(model.benchFamily) · \(model.benchDays) days",
                        "\(model.benchFamily) · \(model.benchDays) 天")
                ) {
                    TileGrid(minimum: 190) {
                        ForEach(scores.rows) { row in
                            StatTile(
                                label: ScoreText.label(row.name, language),
                                value: ScoreText.value(row.name, row.value))
                        }
                    }
                    Text(
                        language.text(
                            "Event recovery is the share of the true emission step the normalised series keeps; weather removed is the share of the weather-driven error that went with it. The shuffled null scores a randomly permuted series: near zero R² is what an honest score looks like.",
                            "事件恢复率是归一化序列保留的真实排放阶跃比例；天气去除率是随天气变化的误差被去除的比例。置换零假设对随机打乱的序列打分：R² 接近零才是可信的结果。")
                    )
                    .font(.caption)
                    .foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
                } accessory: {
                    Button {
                        revealInFinder(scores.path)
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.borderless)
                    .help(language.text("Show scores.json in Finder", "在访达中显示 scores.json"))
                }
            }
            if let series = model.benchSeries {
                SeriesCard(
                    title: language.text("Generated record", "生成的记录"), payload: series,
                    names: series.drawable(["value", "observed"], limit: 1),
                    language: language, context: [])
            }
            worldBenchmarkCard
        }
    }

    /// The F1-F6 harness, with no input table: every family is synthesised
    /// with a known emission truth and the world-model variants are scored.
    private var worldBenchmarkCard: some View {
        Card(
            language.text("World-model benchmark", "世界模型基准"),
            subtitle: language.text(
                "Synthesise the benchmark families and compare coordinate-fixed baselines with the separable latent model: NRMSE, event recovery and the separability gains, one row per group and method.",
                "合成各基准族，比较坐标固定的基线与可分离潜模型：NRMSE、事件恢复率与可分离增益，每组每方法一行。")
        ) {
            FormRow(language.text("Design", "设计")) {
                Segments(
                    label: language.text("Design", "设计"),
                    selection: $model.benchWMKind,
                    options: [
                        ("families", language.text("F1–F6 families", "F1–F6 族")),
                        ("sweep", language.text("Interaction sweep", "交互扫描")),
                    ])
            }
            if model.benchWMKind == "sweep" {
                FormRow(
                    language.text("Strengths", "交互强度"),
                    help: language.text(
                        "The F6 coupling strengths to sweep, comma separated.",
                        "要扫描的 F6 耦合强度，逗号分隔。")
                ) {
                    TextField("0, 0.25, 0.5, 0.75, 1", text: $model.benchWMLambdas)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 360)
                }
            } else {
                FormRow(
                    language.text("Families", "族"),
                    help: language.text(
                        "The benchmark families to run, comma separated.",
                        "要运行的基准族，逗号分隔。")
                ) {
                    TextField("F1_additive, …", text: $model.benchWMFamilies)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 460)
                }
            }
            FormRow(
                language.text("Methods", "方法"),
                help: language.text(
                    "The variants to compare: raw_linear, log1p_linear, raw_gam, log1p_gam, separable_wm and torch_wm.",
                    "要比较的变体：raw_linear、log1p_linear、raw_gam、log1p_gam、separable_wm 与 torch_wm。")
            ) {
                TextField(
                    "raw_linear, log1p_linear, separable_wm", text: $model.benchWMMethods
                )
                .textFieldStyle(.roundedBorder)
                .font(.callout.monospaced())
                .frame(maxWidth: 460)
            }
            FormRow(
                language.text("Days, samples, noise", "天数、抽样、噪声"),
                help: language.text(
                    "Each record's length, the deweathering draws per run, the weather-driven noise scale, and the harness seed (0 keeps its own).",
                    "每条记录的长度、每次去天气的抽样数、天气噪声尺度，以及基准种子（0 用引擎默认）。")
            ) {
                HStack(spacing: 8) {
                    tag(language.text("days", "天数"))
                    NumberStepper(
                        label: language.text("Days", "天数"),
                        value: $model.benchWMDays, range: 10...365, step: 5)
                    tag(language.text("samples", "抽样"))
                    NumberStepper(
                        label: language.text("Samples", "抽样"),
                        value: $model.benchWMSamples, range: 20...500, step: 10)
                    tag(language.text("noise", "噪声"))
                    DecimalField(
                        label: language.text("Noise scale", "噪声尺度"),
                        value: $model.benchWMNoise)
                    tag(language.text("seed", "种子"))
                    NumberStepper(
                        label: language.text("Seed", "种子"),
                        value: $model.benchWMSeed, range: 0...999_999)
                }
            }
            ActionRow(
                title: language.text("Benchmark the world model", "基准世界模型"),
                symbol: "chart.bar.xaxis",
                hint: model.worldBenchmarkParams() == nil
                    ? language.text("Name at least one method", "请至少填写一种方法")
                    : "",
                running: model.busy,
                disabled: model.worldBenchmarkParams() == nil || model.busy
            ) {
                Task { await model.runWorldBenchmark() }
            }
            if let table = model.benchWMTable {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Rows", "行数"),
                        value: model.benchWMRows.formatted())
                    StatTile(
                        label: language.text("Families", "族数"),
                        value: "\(model.benchWMFamiliesDone.count)")
                    StatTile(
                        label: language.text("Methods", "方法数"),
                        value: "\(model.benchWMMethodsDone.count)")
                }
                if !model.benchWMBest.isEmpty {
                    Text(language.text("Best per group", "各组最优"))
                        .font(.caption.weight(.semibold))
                    ForEach(model.benchWMBest) { item in
                        HStack(spacing: 8) {
                            Text(item.group)
                                .font(.caption.monospaced())
                                .frame(maxWidth: 150, alignment: .leading)
                            Text(item.method)
                                .font(.caption)
                                .foregroundStyle(Theme.mutedText)
                            Spacer(minLength: 0)
                            Text(bestSummary(item))
                                .font(.caption.monospacedDigit())
                        }
                    }
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                if let path = model.benchWMPath {
                    PathChip(path: path)
                }
            }
        }
    }

    private func bestSummary(_ item: WorldBenchBest) -> String {
        let nrmse =
            item.nrmsePct.map { String(format: "NRMSE %.2f %%", $0) } ?? "NRMSE —"
        let recovery =
            item.eventRecoveryPct.map { String(format: "recovery %.1f %%", $0) }
            ?? "recovery —"
        return "\(nrmse) · \(recovery)"
    }

    private func tag(_ text: String) -> some View {
        Text(text).font(.caption).foregroundStyle(.secondary)
    }

    /// A labelled integer dial: the caption says what the number is, the
    /// stepper is the only control.
    private func dial(
        _ label: String, _ value: Binding<Int>, _ range: ClosedRange<Int>, _ step: Int
    ) -> some View {
        HStack(spacing: 6) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            NumberStepper(label: label, value: value, range: range, step: step)
        }
    }
}

// MARK: - Polar

struct PolarPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if model.table == nil {
                NeedsTableCard(model: model)
            } else {
                Card(
                    language.text("Polar plot", "极坐标图"),
                    subtitle: language.text(
                        "Each cell is a direction sector and a speed band; its colour is the chosen statistic of the value in it.",
                        "每个格子是一个风向扇区与风速分箱；颜色是该格内所选数值的统计量。")
                ) {
                    column(language.text("Value", "数值"), $model.polarValue)
                    column(language.text("Wind direction", "风向"), $model.polarWindDirection)
                    column(language.text("Wind speed", "风速"), $model.polarWindSpeed)
                    FormRow(
                        language.text("Statistic", "统计量"),
                        help: language.text(
                            "The per-cell summary: the mean, the median, the 95th percentile or the maximum of the value in that sector and speed band.",
                            "每格汇总：该扇区与风速分箱内数值的均值、中位数、95 分位或最大值。")
                    ) {
                        Segments(
                            label: language.text("Statistic", "统计量"),
                            selection: $model.polarStatistic,
                            options: [
                                ("mean", language.text("Mean", "均值")),
                                ("median", language.text("Median", "中位数")),
                                ("p95", "P95"),
                                ("max", language.text("Max", "最大")),
                            ])
                    }
                    if !model.tableHasWind {
                        Text(
                            language.text(
                                "The table has no wind speed and direction (ws and wd, or u10 and v10).",
                                "表中没有风速与风向（ws 与 wd，或 u10 与 v10）。")
                        )
                        .foregroundStyle(.secondary)
                    }
                    Rule()
                    ActionRow(
                        title: language.text("Bin it", "分箱"), symbol: Panel.polar.symbol,
                        disabled: model.tablePath == nil
                    ) {
                        Task { await model.runPolar() }
                    }
                }
                .onAppear { model.ensurePolarColumns() }
                if let polar = model.polar, !polar.cells.isEmpty {
                    Card(
                        language.text(
                            "\(polarStatisticLabel) \(model.polarValue) by wind",
                            "按风分组的 \(model.polarValue) \(polarStatisticLabel)"),
                        subtitle: polar.derived
                            ? language.text(
                                "North is up; the rings are wind speed. Speed and direction are made from u10 and v10.",
                                "上方为北；同心环为风速。风速与风向由 u10 与 v10 推得。")
                            : language.text(
                                "North is up; the rings are wind speed.", "上方为北；同心环为风速。")
                    ) {
                        WindRose(payload: polar, language: language, unit: model.polarValue)
                    }
                }
            }
        }
    }

    /// The chosen statistic's name, for the result card's title.
    private var polarStatisticLabel: String {
        switch model.polarStatistic {
        case "median": return language.text("Median", "中位数")
        case "p95": return "P95"
        case "max": return language.text("Maximum", "最大值")
        default: return language.text("Mean", "均值")
        }
    }

    private func column(_ label: String, _ selection: Binding<String>) -> some View {
        FormRow(label) {
            Picker(label, selection: selection) {
                ForEach(model.table?.numericFields ?? []) { Text($0.name).tag($0.name) }
            }
            .labelsHidden()
            .frame(maxWidth: 260)
        }
    }
}

// MARK: - Data Studio

struct DataStudioPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    private var ready: Bool {
        !model.metSite.isEmpty && Double(model.metLat) != nil && Double(model.metLon) != nil
    }

    var body: some View {
        Page {
            Card(
                language.text("Air-quality stations", "空气质量站点"),
                subtitle: language.text(
                    "Find stations in the UK openair networks, the EEA reporting network or OpenAQ; fetch each station's hourly series and merge it with its own meteorology — one panel-shaped table.",
                    "在英国 openair 网络、EEA 报告网络或 OpenAQ 中查找站点；下载各站逐时序列并与其坐标处气象合并为面板式表格。")
            ) {
                FormRow(language.text("Network", "网络")) {
                    Picker(language.text("Network", "网络"), selection: $model.stationProvider) {
                        Text(language.text("UK openair networks", "英国 openair 网络")).tag("uk")
                        Text("EEA").tag("eea")
                        Text("OpenAQ").tag("openaq")
                    }
                    .labelsHidden()
                    .frame(maxWidth: 260)
                }
                if model.stationProvider == "uk" {
                    FormRow(language.text("UK network", "英国网络")) {
                        Picker(language.text("UK network", "英国网络"), selection: $model.stationSource) {
                            Text("AURN").tag("aurn")
                            Text("AQE").tag("aqe")
                            Text("SAQN").tag("saqn")
                            Text("WAQN").tag("waqn")
                            Text("NI").tag("ni")
                            Text("LMAM").tag("local")
                        }
                        .labelsHidden()
                        .frame(maxWidth: 260)
                    }
                } else {
                    FormRow(language.text("Country (ISO-2)", "国家（ISO-2）")) {
                        field("GB", text: $model.stationCountry, width: 120)
                    }
                }
                if model.stationProvider == "openaq" {
                    FormRow(language.text("OpenAQ key", "OpenAQ 密钥")) {
                        TextField(
                            language.text(
                                "Optional if OPENAQ_API_KEY is set",
                                "若已设置 OPENAQ_API_KEY 可留空"),
                            text: $model.stationKey
                        )
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 320)
                    }
                }
                FormRow(language.text("Pollutants", "污染物")) {
                    field("PM2.5, NO2, O3", text: $model.stationPollutants, width: 240)
                }
                ActionRow(
                    title: language.text("Find stations", "查找站点"),
                    symbol: "magnifyingglass",
                    hint: model.stationListParams() == nil
                        ? language.text("Name at least one pollutant", "请至少填写一种污染物") : "",
                    running: model.busy,
                    disabled: model.stationListParams() == nil || model.busy
                ) {
                    Task { await model.runStationList() }
                }
                if let table = model.stationListTable {
                    StatTile(
                        label: language.text("Stations", "站点"),
                        value: model.stationListRows.formatted(),
                        detail: language.text(
                            "measuring the named pollutants", "测量所填污染物"))
                    PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                    if let path = model.stationListPath {
                        PathChip(
                            path: path,
                            revealLabel: language.text("Show in Finder", "在访达中显示"))
                    }
                }
                Rule()
                FormRow(language.text("Station codes", "站点代码")) {
                    field(
                        language.text("Codes from the table, comma separated", "表中代码，逗号分隔"),
                        text: $model.stationCodes, width: 260)
                }
                FormRow(language.text("From / to", "起止日期")) {
                    HStack(spacing: 10) {
                        field(
                            language.text("3 years back", "三年前"), text: $model.stationFrom,
                            width: 130)
                        field(
                            language.text("3 days ago", "三天前"), text: $model.stationTo,
                            width: 130)
                        Text(language.text("blank: three years back to the latest hour", "留空：三年前至最新时刻"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(language.text("Meteorology", "气象")) {
                    Picker(
                        language.text("Meteorology", "气象"), selection: $model.stationMet
                    ) {
                        Text("Open-Meteo (ERA5)").tag("openmeteo")
                        Text("Copernicus CDS").tag("cds")
                    }
                    .labelsHidden()
                    .frame(maxWidth: 260)
                }
                ActionRow(
                    title: language.text("Fetch and merge", "下载并合并"),
                    symbol: "square.and.arrow.down.on.square",
                    hint: model.stationFetchParams() == nil
                        ? language.text(
                            "Find the stations and name their codes", "请先查找站点并填写代码")
                        : "",
                    running: model.busy,
                    disabled: model.stationFetchParams() == nil || model.busy
                ) {
                    Task { await model.runStationFetch() }
                }
                if let table = model.stationDataTable {
                    TileGrid(minimum: 160) {
                        StatTile(
                            label: language.text("Rows", "行数"),
                            value: model.stationDataRows.formatted())
                        StatTile(
                            label: language.text("Stations", "站点"),
                            value: "\(model.stationDataStations)")
                        if !model.stationDataPollutants.isEmpty {
                            StatTile(
                                label: language.text("Pollutants", "污染物"),
                                value: model.stationDataPollutants.joined(separator: ", "))
                        }
                    }
                    PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                    if let path = model.stationDataPath {
                        PathChip(
                            path: path,
                            revealLabel: language.text("Show in Finder", "在访达中显示"))
                        ActionRow(
                            title: language.text("Open as the working table", "作为当前工作表打开"),
                            symbol: "tablecells",
                            running: model.busy,
                            disabled: model.busy
                        ) {
                            Task {
                                await model.load(path: path)
                                model.panel = .data
                            }
                        }
                    }
                }
            }
            Card(
                language.text("Station weather", "站点气象"),
                subtitle: language.text(
                    "Hourly ERA5-derived meteorology from Open-Meteo (no key). It is written as a CSV and opened as the working table, so a station without its own meteorology can still be normalised.",
                    "从 Open-Meteo 取 ERA5 逐时气象（无需密钥），写成 CSV 并作为当前表格打开——没有自带气象的站点也能做归一化。")
            ) {
                FormRow(language.text("Site name", "站点名称")) {
                    field("MY1", text: $model.metSite, width: 200)
                }
                FormRow(language.text("Latitude", "纬度")) {
                    field("51.5225", text: $model.metLat, width: 140)
                }
                FormRow(language.text("Longitude", "经度")) {
                    field("-0.1546", text: $model.metLon, width: 140)
                }
                Rule()
                FormRow(language.text("From", "起始日期")) {
                    field("2020-01-01", text: $model.metFrom, width: 160)
                }
                FormRow(language.text("To", "结束日期")) {
                    field("2020-12-31", text: $model.metTo, width: 160)
                }
                Rule()
                ActionRow(
                    title: language.text("Fetch the weather", "获取气象"),
                    symbol: "icloud.and.arrow.down",
                    hint: ready
                        ? ""
                        : language.text(
                            "Name the site and give its coordinates", "请填写站点名称与经纬度"),
                    disabled: !ready || model.busy
                ) {
                    Task { await model.fetchMeteo() }
                }
            }
        }
    }

    private func field(_ prompt: String, text: Binding<String>, width: CGFloat) -> some View {
        TextField(prompt, text: text)
            .textFieldStyle(.roundedBorder)
            .monospacedDigit()
            .frame(width: width)
    }
}

/// The benchmark's score keys as words and as numbers: percentages where the
/// engine reports percentages, three decimals for a correlation or an R².
enum ScoreText {
    static func label(_ name: String, _ language: Language) -> String {
        switch name {
        case "nrmse_pct":
            return language.text("NRMSE of the truth's mean", "NRMSE（相对真值均值）")
        case "bias_pct":
            return language.text("Bias", "偏差")
        case "event_recovery_pct":
            return language.text("Event recovery", "事件恢复")
        case "absorption_pct":
            return language.text("Absorption", "吸收")
        case "wrf_linear":
            return language.text("Weather removed", "天气去除")
        case "pearson_r":
            return language.text("Correlation with the truth", "与真值的相关")
        case "cf_r2":
            return language.text("R² against the counterfactual", "对反事实的 R²")
        case "factual_copy_r2":
            return language.text("R² of copying the record", "直接复制记录的 R²")
        case "shuffle_control_r2":
            return language.text("Shuffled null R²", "置换零假设 R²")
        default:
            return name
        }
    }

    static func value(_ name: String, _ value: Double) -> String {
        guard value.isFinite else { return "—" }
        if name == "wrf_linear" { return String(format: "%.1f %%", value * 100) }
        if name.hasSuffix("_pct") { return String(format: "%.1f %%", value) }
        if name == "pearson_r" || name.hasSuffix("_r2") {
            return String(format: "%.3f", value)
        }
        return String(format: "%.4g", value)
    }
}

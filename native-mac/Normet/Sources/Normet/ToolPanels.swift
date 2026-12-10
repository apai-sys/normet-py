import SwiftUI
import UniformTypeIdentifiers

// MARK: - Benchmarks

enum BenchmarkFamily {
    static let all: [(key: String, en: String, zh: String)] = [
        ("F1_additive", "Additive", "加性"), ("F2_multiplicative", "Multiplicative", "乘性"),
        ("F3_titration", "Titration", "滴定"), ("F4_nonstationary", "Non-stationary", "非平稳"),
        ("F5_transport", "Transport", "传输"), ("F6_interaction_dial", "Interaction dial", "交互强度"),
    ]
}

struct BenchmarkPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }

    var body: some View {
        Page {
            Card(L.text("Synthetic benchmark", "合成基准"),
                 subtitle: L.text("A record whose emission trajectory is known exactly: normalise it, then read how much of the event survived.",
                                  "一条排放轨迹已知的记录：对它做归一化，再看事件有多少被保留下来。")) {
                MenuRow(label: L.text("Family", "族"), selection: $model.benchFamily,
                        options: BenchmarkFamily.all.map { ($0.key, "\($0.key.prefix(2)) · \(L.text($0.en, $0.zh))") }, width: 280)
                FormRow(L.text("Length", "长度")) {
                    Stepper("\(model.benchDays) \(L.text("days", "天"))", value: $model.benchDays, in: 30...3650, step: 30).monospacedDigit()
                }
                FormRow(L.text("Record", "记录"),
                        help: L.text("The generated record's first day and sampling frequency; empty and hourly keep the generator's 2023-01-01 hourly record.",
                                     "生成记录的首日与采样频率；留空与逐时表示沿用生成器的 2023-01-01 逐时记录。")) {
                    HStack(spacing: 10) {
                        TextField("2023-01-01", text: $model.benchStartDate).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 120)
                        Segments(label: L.text("Frequency", "频率"), selection: $model.benchFrequency,
                                 options: [("h", L.text("hourly", "逐时")), ("30min", "30 min"), ("15min", "15 min"), ("D", L.text("daily", "逐日"))])
                    }
                }
                if model.benchFamily.hasPrefix("F6") {
                    DecimalRow(label: L.text("Interaction strength", "交互强度"), value: $model.benchLambda,
                               help: L.text("0 keeps the weather effect separable, 1 makes it strongly interacting (default 0.5).", "0 表示天气效应可分离，1 表示强交互（默认 0.5）。"))
                    DecimalRow(label: L.text("Floor clip quantile", "地板截断分位"), value: $model.benchFloorQuantile,
                               help: L.text("Concentrations are clipped at this quantile; 0 leaves them unclipped.", "浓度在该分位处截断；0 表示不截断。"))
                }
                FormRow(L.text("Event", "事件"),
                        help: L.text("When the emission step starts, how long it lasts and how far it falls; 0 keeps the family's own event.",
                                     "排放阶跃的起始日、持续天数与下降幅度；0 表示沿用该族自带的设置。")) {
                    HStack(spacing: 14) {
                        DialStepper(label: L.text("Start, day", "起始，天"), value: $model.benchEventStartDay, range: 0...3650, step: 10)
                        DialStepper(label: L.text("Duration, days", "持续，天"), value: $model.benchEventDurationDays, range: 0...730, step: 7)
                        HStack(spacing: 6) {
                            DecimalField(label: L.text("Reduction, percent", "降幅，百分数"), value: $model.benchEventReductionPct)
                            Caption(L.text("reduction, %", "降幅，%"))
                        }
                    }
                }
                FormRow(L.text("Trend, noise, seed", "趋势、噪声、种子"),
                        help: L.text("Percent per year (negative for a decline), the weather-driven noise scale, and the generator seed; leave at zero for the engine's defaults.",
                                     "每年百分比（负值为下降）、天气驱动的噪声尺度，以及生成器种子；留 0 使用引擎默认值。")) {
                    HStack(spacing: 14) {
                        HStack(spacing: 6) { DecimalField(label: L.text("Trend, percent per year", "趋势，百分每年"), value: $model.benchTrendPct); Caption("%/y") }
                        HStack(spacing: 6) { Caption(L.text("Noise", "噪声")); DecimalField(label: L.text("Noise standard deviation", "噪声标准差"), value: $model.benchNoiseSD) }
                        DialStepper(label: L.text("Seed", "种子"), value: $model.benchSeed, range: 0...999_999)
                    }
                }
                Rule()
                ActionRow(title: L.text("Generate the benchmark", "生成基准"), symbol: Panel.benchmark.symbol, running: model.busy, disabled: model.busy) {
                    Task { await model.runBenchmark() }
                }
                FormRow(L.text("Null control", "零假设对照"),
                        help: L.text("Also score a randomly shuffled copy: an honest score sits near zero R².", "同时对随机打乱的副本打分：可信的结果 R² 应接近零。")) {
                    ToggleChip(text: "--shuffle-control", on: model.benchShuffle,
                               help: L.text("Score the shuffled null alongside the real series", "在真实序列之外同时给置换零假设打分")) { model.benchShuffle.toggle() }
                }
                Rule()
                ActionRow(title: L.text("Score the normalisation", "为归一化结果打分"), symbol: "checkmark.seal",
                          hint: model.normalisedPath == nil
                            ? L.text("Normalise the generated record first, then score it here", "请先对生成的记录做归一化，再在此打分")
                            : L.text("Compares the normalised column with the known emission trajectory", "把归一化列与已知排放轨迹对比"),
                          running: model.busy, disabled: model.normalisedPath == nil || model.busy) {
                    Task { await model.runBenchmarkScore() }
                }
            }
            if let scores = model.benchmarkScores {
                Card(L.text("Against the known truth", "对照已知真值"),
                     subtitle: L.text("\(model.benchFamily) · \(model.benchDays) days", "\(model.benchFamily) · \(model.benchDays) 天")) {
                    TileGrid(minimum: 190) {
                        ForEach(scores.rows) { StatTile(label: ScoreText.label($0.name, L), value: ScoreText.value($0.name, $0.value)) }
                    }
                    Caption(L.text("Event recovery is the share of the true emission step the normalised series keeps; weather removed is the share of the weather-driven error that went with it. The shuffled null scores a randomly permuted series: near zero R² is what an honest score looks like.",
                                   "事件恢复率是归一化序列保留的真实排放阶跃比例；天气去除率是随天气变化的误差被去除的比例。置换零假设对随机打乱的序列打分：R² 接近零才是可信的结果。"), muted: true)
                } accessory: {
                    Button { revealInFinder(scores.path) } label: { Image(systemName: "folder") }
                        .buttonStyle(.borderless).help(L.text("Show scores.json in Finder", "在访达中显示 scores.json"))
                }
            }
            if let series = model.benchSeries {
                SeriesCard(title: L.text("Generated record", "生成的记录"), payload: series,
                           names: series.drawable(["value", "observed"], limit: 1), language: L, context: [])
            }
            worldBenchmarkCard
        }
    }

    private var worldBenchmarkCard: some View {
        Card(L.text("World-model benchmark", "世界模型基准"),
             subtitle: L.text("Synthesise the benchmark families and compare coordinate-fixed baselines with the separable latent model: NRMSE, event recovery and the separability gains, one row per group and method.",
                              "合成各基准族，比较坐标固定的基线与可分离潜模型：NRMSE、事件恢复率与可分离增益，每组每方法一行。")) {
            SegmentRow(label: L.text("Design", "设计"), selection: $model.benchWMKind,
                       options: [("families", L.text("F1–F6 families", "F1–F6 族")), ("sweep", L.text("Interaction sweep", "交互扫描"))])
            if model.benchWMKind == "sweep" {
                TextRow(label: L.text("Strengths", "交互强度"), placeholder: "0, 0.25, 0.5, 0.75, 1", text: $model.benchWMLambdas,
                        help: L.text("The F6 coupling strengths to sweep, comma separated.", "要扫描的 F6 耦合强度，逗号分隔。"), mono: true, width: 360)
            } else {
                TextRow(label: L.text("Families", "族"), placeholder: "F1_additive, …", text: $model.benchWMFamilies,
                        help: L.text("The benchmark families to run, comma separated.", "要运行的基准族，逗号分隔。"), mono: true, width: 460)
            }
            TextRow(label: L.text("Methods", "方法"), placeholder: "raw_linear, log1p_linear, separable_wm", text: $model.benchWMMethods,
                    help: L.text("The variants to compare: raw_linear, log1p_linear, raw_gam, log1p_gam, separable_wm and torch_wm.",
                                 "要比较的变体：raw_linear、log1p_linear、raw_gam、log1p_gam、separable_wm 与 torch_wm。"), mono: true, width: 460)
            FormRow(L.text("Days, samples, noise", "天数、抽样、噪声"),
                    help: L.text("Each record's length, the deweathering draws per run, the weather-driven noise scale, and the harness seed (0 keeps its own).",
                                 "每条记录的长度、每次去天气的抽样数、天气噪声尺度，以及基准种子（0 用引擎默认）。")) {
                HStack(spacing: 8) {
                    DialStepper(label: L.text("days", "天数"), value: $model.benchWMDays, range: 10...365, step: 5)
                    DialStepper(label: L.text("samples", "抽样"), value: $model.benchWMSamples, range: 20...500, step: 10)
                    Caption(L.text("noise", "噪声")); DecimalField(label: L.text("Noise scale", "噪声尺度"), value: $model.benchWMNoise)
                    DialStepper(label: L.text("seed", "种子"), value: $model.benchWMSeed, range: 0...999_999)
                }
            }
            ActionRow(title: L.text("Benchmark the world model", "基准世界模型"), symbol: "chart.bar.xaxis",
                      hint: model.worldBenchmarkParams() == nil ? L.text("Name at least one method", "请至少填写一种方法") : "",
                      running: model.busy, disabled: model.worldBenchmarkParams() == nil || model.busy) {
                Task { await model.runWorldBenchmark() }
            }
            if let table = model.benchWMTable {
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Rows", "行数"), value: model.benchWMRows.formatted())
                    StatTile(label: L.text("Families", "族数"), value: "\(model.benchWMFamiliesDone.count)")
                    StatTile(label: L.text("Methods", "方法数"), value: "\(model.benchWMMethodsDone.count)")
                }
                if !model.benchWMBest.isEmpty {
                    Text(L.text("Best per group", "各组最优")).font(.caption.weight(.semibold))
                    ForEach(model.benchWMBest) { item in
                        HStack(spacing: 8) {
                            Text(item.group).font(.caption.monospaced()).frame(maxWidth: 150, alignment: .leading)
                            Text(item.method).font(.caption).foregroundStyle(Theme.mutedText)
                            Spacer(minLength: 0)
                            let nrmse = item.nrmsePct.map { String(format: "NRMSE %.2f %%", $0) } ?? "NRMSE —"
                            let rec = item.eventRecoveryPct.map { String(format: "recovery %.1f %%", $0) } ?? "recovery —"
                            Text("\(nrmse) · \(rec)").font(.caption.monospacedDigit())
                        }
                    }
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: L)
                if let path = model.benchWMPath { PathChip(path: path) }
            }
        }
    }
}

// MARK: - Polar

struct PolarPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }

    var body: some View {
        Page {
            if model.table == nil { NeedsTableCard(model: model) }
            else {
                let cols = model.table?.numericFields.map(\.name) ?? []
                Card(L.text("Polar plot", "极坐标图"),
                     subtitle: L.text("Each cell is a direction sector and a speed band; its colour is the chosen statistic of the value in it.",
                                      "每个格子是一个风向扇区与风速分箱；颜色是该格内所选数值的统计量。")) {
                    ColumnMenuRow(label: L.text("Value", "数值"), selection: $model.polarValue, columns: cols, width: 260)
                    ColumnMenuRow(label: L.text("Wind direction", "风向"), selection: $model.polarWindDirection, columns: cols, width: 260)
                    ColumnMenuRow(label: L.text("Wind speed", "风速"), selection: $model.polarWindSpeed, columns: cols, width: 260)
                    SegmentRow(label: L.text("Statistic", "统计量"),
                               help: L.text("The per-cell summary: the mean, the median, the 95th percentile or the maximum of the value in that sector and speed band.",
                                            "每格汇总：该扇区与风速分箱内数值的均值、中位数、95 分位或最大值。"),
                               selection: $model.polarStatistic,
                               options: [("mean", L.text("Mean", "均值")), ("median", L.text("Median", "中位数")), ("p95", "P95"), ("max", L.text("Max", "最大"))])
                    if !model.tableHasWind {
                        Text(L.text("The table has no wind speed and direction (ws and wd, or u10 and v10).", "表中没有风速与风向（ws 与 wd，或 u10 与 v10）。")).foregroundStyle(.secondary)
                    }
                    Rule()
                    ActionRow(title: L.text("Bin it", "分箱"), symbol: Panel.polar.symbol, disabled: model.tablePath == nil) {
                        Task { await model.runPolar() }
                    }
                }
                .onAppear { model.ensurePolarColumns() }
                if let polar = model.polar, !polar.cells.isEmpty {
                    let stat = switch model.polarStatistic {
                    case "median": L.text("Median", "中位数"); case "p95": "P95"
                    case "max": L.text("Maximum", "最大值"); default: L.text("Mean", "均值")
                    }
                    let prettyVar = ChemicalFormula.format(model.polarValue)
                    Card(L.text("\(stat) \(prettyVar) by wind", "按风分组的 \(prettyVar) \(stat)"),
                         subtitle: polar.derived
                            ? L.text("North is up; the rings are wind speed. Speed and direction are made from u10 and v10.", "上方为北；同心环为风速。风速与风向由 u10 与 v10 推得。")
                            : L.text("North is up; the rings are wind speed.", "上方为北；同心环为风速。")) {
                        WindRose(payload: polar, language: L, unit: model.polarValue)
                    } accessory: {
                        PrintFigureButton(model: model, kind: "polar")
                    }
                }
            }
        }
    }
}

// MARK: - Data Studio

struct DataStudioPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    private var ready: Bool { !model.metSite.isEmpty && Double(model.metLat) != nil && Double(model.metLon) != nil }

    var body: some View {
        Page {
            Card(L.text("Air-quality stations", "空气质量站点"),
                 subtitle: L.text("Find stations in the UK openair networks, the EEA reporting network or OpenAQ; fetch each station's hourly series and merge it with its own meteorology — one panel-shaped table.",
                                  "在英国 openair 网络、EEA 报告网络或 OpenAQ 中查找站点；下载各站逐时序列并与其坐标处气象合并为面板式表格。")) {
                MenuRow(label: L.text("Network", "网络"), selection: $model.stationProvider,
                        options: [("uk", L.text("UK openair networks", "英国 openair 网络")), ("eea", "EEA"), ("openaq", "OpenAQ")], width: 260)
                if model.stationProvider == "uk" {
                    MenuRow(label: L.text("UK network", "英国网络"), selection: $model.stationSource,
                            options: [("aurn", "AURN"), ("aqe", "AQE"), ("saqn", "SAQN"), ("waqn", "WAQN"), ("ni", "NI"), ("local", "LMAM")], width: 260)
                } else {
                    TextRow(label: L.text("Country (ISO-2)", "国家（ISO-2）"), placeholder: "GB", text: $model.stationCountry, width: 120)
                }
                if model.stationProvider == "openaq" {
                    TextRow(label: L.text("OpenAQ key", "OpenAQ 密钥"),
                            placeholder: L.text("Optional if OPENAQ_API_KEY is set", "若已设置 OPENAQ_API_KEY 可留空"),
                            text: $model.stationKey, width: 320)
                }
                TextRow(label: L.text("Pollutants", "污染物"), placeholder: "PM2.5, NO2, O3", text: $model.stationPollutants, width: 240)
                ActionRow(title: L.text("Find stations", "查找站点"), symbol: "magnifyingglass",
                          hint: model.stationListParams() == nil ? L.text("Name at least one pollutant", "请至少填写一种污染物") : "",
                          running: model.busy, disabled: model.stationListParams() == nil || model.busy) {
                    Task { await model.runStationList() }
                }
                if let table = model.stationListTable {
                    StatTile(label: L.text("Stations", "站点"), value: model.stationListRows.formatted(), detail: L.text("measuring the named pollutants", "测量所填污染物"))
                    PreviewGrid(columns: table.columns, rows: table.preview, language: L)
                    if let path = model.stationListPath { PathChip(path: path, revealLabel: L.text("Show in Finder", "在访达中显示")) }
                }
                Rule()
                TextRow(label: L.text("Station codes", "站点代码"), placeholder: L.text("Codes from the table, comma separated", "表中代码，逗号分隔"), text: $model.stationCodes, width: 260)
                FormRow(L.text("From / to", "起止日期")) {
                    HStack(spacing: 10) {
                        field(L.text("3 years back", "三年前"), text: $model.stationFrom, width: 130)
                        field(L.text("3 days ago", "三天前"), text: $model.stationTo, width: 130)
                        Caption(L.text("blank: three years back to the latest hour", "留空：三年前至最新时刻"))
                    }
                }
                MenuRow(label: L.text("Meteorology", "气象"), selection: $model.stationMet,
                        options: [("openmeteo", "Open-Meteo (ERA5)"), ("cds", "Copernicus CDS")], width: 260)
                ActionRow(title: L.text("Fetch and merge", "下载并合并"), symbol: "square.and.arrow.down.on.square",
                          hint: model.stationFetchParams() == nil ? L.text("Find the stations and name their codes", "请先查找站点并填写代码") : "",
                          running: model.busy, disabled: model.stationFetchParams() == nil || model.busy) {
                    Task { await model.runStationFetch() }
                }
                if let table = model.stationDataTable {
                    TileGrid(minimum: 160) {
                        StatTile(label: L.text("Rows", "行数"), value: model.stationDataRows.formatted())
                        StatTile(label: L.text("Stations", "站点"), value: "\(model.stationDataStations)")
                        if !model.stationDataPollutants.isEmpty {
                            StatTile(label: L.text("Pollutants", "污染物"), value: model.stationDataPollutants.joined(separator: ", "))
                        }
                    }
                    PreviewGrid(columns: table.columns, rows: table.preview, language: L)
                    if let path = model.stationDataPath {
                        PathChip(path: path, revealLabel: L.text("Show in Finder", "在访达中显示"))
                        ActionRow(title: L.text("Open as the working table", "作为当前工作表打开"), symbol: "tablecells",
                                  running: model.busy, disabled: model.busy) {
                            Task { await model.load(path: path); model.panel = .data }
                        }
                    }
                }
            }
            Card(L.text("Station weather", "站点气象"),
                 subtitle: L.text("Hourly ERA5-derived meteorology from Open-Meteo (no key). It is written as a CSV and opened as the working table, so a station without its own meteorology can still be normalised.",
                                  "从 Open-Meteo 取 ERA5 逐时气象（无需密钥），写成 CSV 并作为当前表格打开——没有自带气象的站点也能做归一化。")) {
                FormRow(L.text("Site name", "站点名称")) { field("MY1", text: $model.metSite, width: 200) }
                FormRow(L.text("Latitude", "纬度")) { field("51.5225", text: $model.metLat, width: 140) }
                FormRow(L.text("Longitude", "经度")) { field("-0.1546", text: $model.metLon, width: 140) }
                Rule()
                FormRow(L.text("From", "起始日期")) { field("2020-01-01", text: $model.metFrom, width: 160) }
                FormRow(L.text("To", "结束日期")) { field("2020-12-31", text: $model.metTo, width: 160) }
                Rule()
                ActionRow(title: L.text("Fetch the weather", "获取气象"), symbol: "icloud.and.arrow.down",
                          hint: ready ? "" : L.text("Name the site and give its coordinates", "请填写站点名称与经纬度"),
                          disabled: !ready || model.busy) { Task { await model.fetchMeteo() } }
            }
        }
    }

    private func field(_ prompt: String, text: Binding<String>, width: CGFloat) -> some View {
        TextField(prompt, text: text).textFieldStyle(.roundedBorder).monospacedDigit().frame(width: width)
    }
}

enum ScoreText {
    static func label(_ name: String, _ language: Language) -> String {
        switch name {
        case "nrmse_pct": language.text("NRMSE of the truth's mean", "NRMSE（相对真值均值）")
        case "bias_pct": language.text("Bias", "偏差")
        case "event_recovery_pct": language.text("Event recovery", "事件恢复")
        case "absorption_pct": language.text("Absorption", "吸收")
        case "wrf_linear": language.text("Weather removed", "天气去除")
        case "pearson_r": language.text("Correlation with the truth", "与真值的相关")
        case "cf_r2": language.text("R² against the counterfactual", "对反事实的 R²")
        case "factual_copy_r2": language.text("R² of copying the record", "直接复制记录的 R²")
        case "shuffle_control_r2": language.text("Shuffled null R²", "置换零假设 R²")
        default: name
        }
    }

    static func value(_ name: String, _ value: Double) -> String {
        guard value.isFinite else { return "—" }
        if name == "wrf_linear" { return String(format: "%.1f %%", value * 100) }
        if name.hasSuffix("_pct") { return String(format: "%.1f %%", value) }
        if name == "pearson_r" || name.hasSuffix("_r2") { return String(format: "%.3f", value) }
        return String(format: "%.4g", value)
    }
}

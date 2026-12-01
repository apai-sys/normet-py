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
                Rule()
                ActionRow(
                    title: language.text("Generate the benchmark", "生成基准"),
                    symbol: Panel.benchmark.symbol,
                    running: model.busy, disabled: model.busy
                ) {
                    Task { await model.runBenchmark() }
                }
            }
            if let series = model.benchSeries {
                SeriesCard(
                    title: language.text("Generated record", "生成的记录"), payload: series,
                    names: series.drawable(["value", "observed"], limit: 1),
                    language: language, context: [])
            }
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
                        "Each cell is a direction sector and a speed band; its colour is the mean of the chosen value in it.",
                        "每个格子是一个风向扇区与风速分箱；颜色是该格内所选数值的平均。")
                ) {
                    column(language.text("Value", "数值"), $model.polarValue)
                    column(language.text("Wind direction", "风向"), $model.polarWindDirection)
                    column(language.text("Wind speed", "风速"), $model.polarWindSpeed)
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
                        language.text("Mean \(model.polarValue) by wind", "按风分组的 \(model.polarValue) 均值"),
                        subtitle: language.text(
                            "North is up; the rings are wind speed.", "上方为北；同心环为风速。")
                    ) {
                        WindRose(payload: polar, language: language, unit: model.polarValue)
                    }
                }
            }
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

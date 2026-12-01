import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - World model

struct WorldModelPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if model.table == nil {
                NeedsTableCard(model: model)
            } else {
                setup
                if model.completed.contains("world-model"), let series = model.series {
                    SeriesCard(
                        title: language.text("Normalised by the world model", "世界模型归一化结果"),
                        payload: series,
                        names: series.drawable(["observed", "normalised", "factual"]),
                        language: language)
                    ReadingCard(
                        title: language.text("Separability and diagnostics", "可分离性与诊断"),
                        text: model.reading, language: language)
                }
            }
        }
    }

    private var setup: some View {
        Card(
            language.text("Separable world model", "可分离世界模型"),
            subtitle: language.text(
                "A meteorological action in latent space normalises the target, with its separability certificate.",
                "在潜空间中拟合气象动作，对目标归一化并给出可分离性证书。")
        ) {
            FormRow(language.text("Action head", "气象头")) {
                Segments(
                    label: language.text("Action head", "气象头"), selection: $model.metHead,
                    options: [
                        ("gam", "GAM"), ("linear", language.text("Linear", "线性")),
                        ("poly", language.text("Polynomial", "多项式")),
                        ("tree", language.text("Tree", "树")),
                    ])
            }
            ValueRow(
                label: language.text("Target", "目标"),
                value: model.target.isEmpty ? "—" : model.target, mono: true)
            ValueRow(
                label: language.text("Meteorology", "气象变量"),
                value: model.covariateList.isEmpty
                    ? "—" : model.covariateList.joined(separator: ", "), mono: true)
            FormRow(language.text("Resample draws", "重采样次数")) {
                SamplesStepper(model: model)
            }
            Rule()
            ActionRow(
                title: language.text("Fit the world model", "拟合世界模型"),
                hint: model.busy
                    ? language.text("A job is running", "有任务正在运行")
                    : (model.covariateList.isEmpty
                        ? language.text("Choose covariates on Model", "请在“模型”页选择协变量") : ""),
                running: model.busy,
                disabled: !model.canFit
            ) {
                Task { await model.runWorldModel() }
            }
        }
    }
}

// MARK: - Network

struct NetworkPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Station network", "站点网络"),
                subtitle: language.text(
                    "One latent model per site, then the panel split into a shared regional plume and station-local residuals.",
                    "每站一个潜模型，再把面板分解为共享区域羽流与站点局地残差。")
            ) {
                FormRow(language.text("Pooled table", "面板表格")) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"),
                        path: model.networkPanelPath,
                        placeholder: language.text(
                            "Columns date, ID, value; one row per station and time",
                            "含 date、ID、value 列；每行一个站点与时间")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            model.useNetworkPanel(path)
                        }
                    }
                }
                FormRow(language.text("Draws", "抽样次数")) {
                    Stepper(
                        "\(model.networkSamples)", value: $model.networkSamples, in: 10...300,
                        step: 10
                    )
                    .monospacedDigit()
                }
                FormRow(
                    language.text("Meteorology", "气象变量"),
                    help: language.text(
                        "Each site is fitted on the covariates ticked on Model.",
                        "逐站拟合使用“模型”页勾选的协变量。")
                ) {
                    if model.covariateList.isEmpty {
                        Pill(
                            text: language.text("none chosen", "未选择"), tone: .warning)
                    } else {
                        Flow {
                            ForEach(model.covariateList, id: \.self) { Chip(text: $0) }
                        }
                    }
                }
                Rule()
                ActionRow(
                    title: language.text("Fit the network", "拟合网络"),
                    symbol: Panel.network.symbol,
                    hint: model.networkPanelPath == nil
                        ? language.text("Choose a pooled table", "请选择面板表格")
                        : (model.covariateList.isEmpty
                            ? language.text(
                                "Tick meteorology on Model", "请在“模型”页勾选气象变量") : ""),
                    disabled: model.networkPanelPath == nil || model.covariateList.isEmpty
                        || model.busy
                ) {
                    Task { await model.runNetwork() }
                }
            }
            if let payload = model.networkSites, !payload.sites.isEmpty {
                shares(payload)
            }
        }
    }

    private func shares(_ payload: NetworkPayload) -> some View {
        Card(
            language.text("Regional share of variance", "区域方差份额"),
            subtitle: payload.varianceRatio.map {
                String(
                    format: language.text(
                        "Regional factor 1 carries %.0f %% of the panel.",
                        "第一区域因子承担面板的 %.0f %%。"), 100 * $0)
            }
        ) {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                GridRow {
                    Text(language.text("Site", "站点"))
                    Text(language.text("Share of the plume", "羽流份额"))
                        .gridColumnAlignment(.leading)
                    Text("")
                    Text(language.text("Regional var.", "区域方差"))
                        .gridColumnAlignment(.trailing)
                    Text(language.text("Local var.", "局地方差"))
                        .gridColumnAlignment(.trailing)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(Theme.mutedText)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(payload.sites) { site in
                    GridRow {
                        Text(site.site).fontWeight(.medium)
                        ShareBar(fraction: site.regionalShare)
                            .frame(minWidth: 160)
                        Text(String(format: "%.0f %%", 100 * site.regionalShare))
                            .monospacedDigit()
                            .gridColumnAlignment(.trailing)
                        Text(variance(site.regionalVariance)).monospacedDigit()
                        Text(variance(site.localVariance)).monospacedDigit()
                    }
                }
            }
        }
    }

    private func variance(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.3g", value)
    }
}

/// A share of one as a thin bar on its track.
struct ShareBar: View {
    let fraction: Double

    var body: some View {
        GeometryReader { geometry in
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.accentWash)
                Capsule()
                    .fill(Theme.series1)
                    .frame(width: geometry.size.width * min(max(fraction, 0), 1))
            }
        }
        .frame(height: 8)
        .accessibilityElement()
        .accessibilityValue(String(format: "%.0f %%", 100 * fraction))
    }
}

// MARK: - Transport

struct TransportPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Joint footprint inversion", "多受体足迹联合反演"),
                subtitle: language.text(
                    "One source field fitted to every receptor's series at once. One footprint per line, written NAME=path.",
                    "一个源场同时拟合各受体的序列。每行一个足迹，写作 NAME=path。")
            ) {
                FormRow(language.text("Footprints", "足迹文件")) {
                    VStack(alignment: .leading, spacing: 8) {
                        ZStack(alignment: .topLeading) {
                            TextEditor(text: $model.footprintSpecs)
                                .font(.callout.monospaced())
                                .scrollContentBackground(.hidden)
                                .padding(6)
                            if model.footprintSpecs.isEmpty {
                                Text("MY1=/path/to/MY1_footprint.nc")
                                    .font(.callout.monospaced())
                                    .foregroundStyle(.tertiary)
                                    .padding(.horizontal, 11)
                                    .padding(.vertical, 6)
                                    .allowsHitTesting(false)
                            }
                        }
                        .frame(height: 110)
                        .well()
                        Button {
                            addFootprint()
                        } label: {
                            Label(
                                language.text("Add a footprint file…", "添加足迹文件…"),
                                systemImage: "plus")
                        }
                        .controlSize(.small)
                    }
                }
                FormRow(language.text("Series", "观测序列")) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"),
                        path: model.transportSeries,
                        placeholder: language.text(
                            "Wide CSV: one column per receptor", "宽表 CSV：每个受体一列")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            model.transportSeries = path
                        }
                    }
                }
                Rule()
                ActionRow(
                    title: language.text("Invert", "反演"),
                    symbol: Panel.transport.symbol,
                    hint: model.footprintSpecs.isEmpty
                        ? language.text("Add at least one footprint", "请至少添加一个足迹")
                        : (model.transportSeries == nil
                            ? language.text("Choose the observed series", "请选择观测序列") : ""),
                    running: model.busy,
                    disabled: model.transportSeries == nil || model.footprintSpecs.isEmpty
                        || model.busy
                ) {
                    Task { await model.runInversion() }
                }
            }
            ReadingCard(
                title: language.text("The engine's reading", "引擎的解读"),
                text: model.inversionText, language: language)
        }
    }

    private func addFootprint() {
        guard let path = chooseFile([.data]) else { return }
        let name = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
        var text = model.footprintSpecs
        if !text.isEmpty && !text.hasSuffix("\n") { text += "\n" }
        model.footprintSpecs = text + "\(name)=\(path)"
    }
}

// MARK: - Synthetic control

struct SCMPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Synthetic control", "合成控制"),
                subtitle: language.text(
                    "One row per unit and timestamp. The counterfactual is built from donor units before the cutoff, and the effect is read after it.",
                    "每行是一个单元与时间戳。反事实由断点前的供体构造，效应在断点后读取。")
            ) {
                FormRow(language.text("Panel table", "面板表格")) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"), path: model.panelPath,
                        placeholder: language.text(
                            "Columns date, ID (unit), value (outcome)",
                            "含 date、ID（单元）、value（结果）列")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            Task { await model.usePanel(path) }
                        }
                    }
                }
                FormRow(language.text("Treated unit", "处理单元")) {
                    TextField(
                        language.text("Unit name as in the table", "表中的单元名"),
                        text: $model.treatedUnit
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 260)
                }
                FormRow(language.text("Cutoff date", "断点日期")) {
                    TextField("YYYY-MM-DD", text: $model.cutoff)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(maxWidth: 160)
                }
                Rule()
                ActionRow(
                    title: language.text("Fit the counterfactual", "拟合反事实"),
                    symbol: Panel.scm.symbol,
                    hint: missing,
                    running: model.busy,
                    disabled: !missing.isEmpty || model.busy
                ) {
                    Task { await model.runSCM() }
                }
            }
            if let series = model.scmSeries {
                SeriesCard(
                    title: language.text("Observed and synthetic", "观测与合成对照"),
                    payload: series,
                    names: series.drawable(["observed", "synthetic"], limit: 2),
                    language: language,
                    context: [], dashed: ["synthetic"])
            }
        }
    }

    private var missing: String {
        if model.panelPath == nil { return language.text("Choose a panel table", "请选择面板表格") }
        if model.treatedUnit.isEmpty {
            return language.text("Name the treated unit", "请填写处理单元")
        }
        if model.cutoff.isEmpty { return language.text("Give the cutoff date", "请填写断点日期") }
        return ""
    }
}

import SwiftUI
import UniformTypeIdentifiers

// MARK: - Report

struct ReportPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Run report", "运行报告"),
                subtitle: language.text(
                    "The engine's own HTML report of a run: the settings, the fit and the figures, written beside the archive.",
                    "引擎为一次运行生成的 HTML 报告：设置、拟合与图，写在档案旁边。")
            ) {
                FormRow(language.text("Run archive", "运行档案")) {
                    HStack(spacing: 8) {
                        FilePickRow(
                            button: language.text("Choose…", "选择…"), path: model.reportRun,
                            placeholder: "run.joblib"
                        ) {
                            if let path = chooseFile([.data]) { model.useReportRun(path) }
                        }
                        if let latest = model.latestResultRun ?? model.latestRun,
                            latest != model.reportRun
                        {
                            Button {
                                model.useReportRun(latest)
                            } label: {
                                Label(
                                    language.text("Use the latest run", "使用最近一次运行"),
                                    systemImage: "clock.arrow.circlepath")
                            }
                            .help(latest)
                        }
                    }
                }
                FormRow(
                    language.text("Title", "标题"),
                    help: language.text(
                        "A title for the report; empty uses the engine's own.",
                        "报告标题；留空使用引擎默认标题。")
                ) {
                    TextField(language.text("Report title", "报告标题"), text: $model.reportTitle)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 360)
                }
                FormRow(
                    language.text("Output", "输出"),
                    help: language.text(
                        "The report speaks the window's language; Markdown metadata follows the file extension.",
                        "报告使用窗口语言；Markdown 由文件扩展名决定。")
                ) {
                    Segments(
                        label: language.text("Output", "输出"),
                        selection: $model.reportFormat,
                        options: [("html", "HTML"), ("md", "Markdown")])
                }
                FormRow(
                    language.text("Print figure", "排版图"),
                    help: language.text(
                        "Embed the figure last laid out for print in the HTML report as an inline image. Only PNG, SVG and JPEG can ride in a page; PDF and TIFF stay separate files.",
                        "把最近排版的图以内嵌图片写入 HTML 报告。只有 PNG、SVG、JPEG 能嵌入页面；PDF 与 TIFF 仍是独立文件。")
                ) {
                    ToggleChip(
                        text: language.text("Embed", "嵌入"),
                        on: model.reportEmbedFigure,
                        help: model.figurePath.map { ($0 as NSString).lastPathComponent } ?? "",
                        detail: model.figurePath.map { ($0 as NSString).lastPathComponent } ?? ""
                    ) { model.reportEmbedFigure.toggle() }
                    .disabled(!model.canEmbedFigure)
                }
                Rule()
                ActionRow(
                    title: language.text("Render the report", "生成报告"),
                    symbol: Panel.report.symbol,
                    hint: model.reportRun == nil
                        ? language.text(
                            "Choose the archive a training run wrote", "选择训练运行写出的档案")
                        : "",
                    running: model.busy,
                    disabled: model.reportRun == nil || model.busy
                ) {
                    Task { await model.runReport() }
                }
            }
            if let path = model.reportPath {
                Notice(
                    language.text("The report is written", "报告已生成"), message: path, tone: .good
                ) {
                    Button(language.text("Open", "打开")) {
                        NSWorkspace.shared.open(URL(fileURLWithPath: path))
                    }
                    .prominent()
                    Button(language.text("Show in Finder", "在访达中显示")) { revealInFinder(path) }
                }
            }
            Card(
                language.text("Figure for print", "期刊排版"),
                subtitle: language.text(
                    "Lay a finished result out at a journal's print size. Preflight reads the guide back and names any label below its floor.",
                    "按期刊的印刷尺寸重排一个已完成的结果。预检按该刊制图指南复查，指出低于下限的标签。")
            ) {
                if model.availableFigureKinds.isEmpty {
                    Text(
                        language.text(
                            "Load a table for the polar, rose, cycle and series views, or finish a normalise, decomposition, imputation, cluster, attention, dependence, synthetic-control, event-study, placebo, uncertainty, source-map, inversion, rollout, world-model, interaction or anomaly result first; its files are the figure's input.",
                            "请先载入表格（极坐标、风玫瑰、周期与序列视图）或完成归一化、分解、缺失填补、聚类、注意力、依赖、合成控制、事件研究、安慰剂、不确定性、源区地图、反演、轨迹、世界模型、交互或异常检测结果；其结果文件就是排版的输入。")
                    )
                    .foregroundStyle(.secondary)
                } else {
                    FormRow(language.text("Result", "结果")) {
                        Picker(
                            language.text("Result", "结果"),
                            selection: Binding(
                                get: { model.effectiveFigureKind },
                                set: { model.figureKind = $0 })
                        ) {
                            ForEach(model.availableFigureKinds, id: \.self) { kind in
                                Text(kindLabel(kind)).tag(kind)
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: 260)
                    }
                    FormRow(
                        language.text("Journal", "期刊"),
                        help: language.text(
                            "The publisher's artwork guide: column width, type floor and file rules.",
                            "出版商的制图指南：栏宽、字号下限与文件规范。")
                    ) {
                        Picker(
                            language.text("Journal", "期刊"),
                            selection: $model.figurePreset
                        ) {
                            Text("Elsevier").tag("elsevier")
                            Text("Nature").tag("nature")
                            Text("Copernicus").tag("copernicus")
                            Text("ACS").tag("acs")
                        }
                        .labelsHidden()
                        .frame(maxWidth: 200)
                    }
                    FormRow(
                        language.text("Width", "宽度"),
                        help: language.text(
                            "Print width in millimetres; 0 takes the guide's suggested column.",
                            "印刷宽度（毫米）；0 采用指南建议的栏宽。")
                    ) {
                        HStack(spacing: 8) {
                            DecimalField(
                                label: language.text("Width", "宽度"), value: $model.figureWidth)
                            Text(language.text("mm · 0 uses the guide", "mm · 0 采用指南栏宽"))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    FormRow(
                        language.text("Height", "高度"),
                        help: language.text(
                            "Print height in millimetres; 0 keeps the height the figure's panels need.",
                            "印刷高度（毫米）；0 保持各面板所需的高度。")
                    ) {
                        HStack(spacing: 8) {
                            DecimalField(
                                label: language.text("Height", "高度"), value: $model.figureHeight)
                            Text(language.text("mm · 0 as needed", "mm · 0 按需"))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    FormRow(language.text("Format", "格式")) {
                        Segments(
                            label: language.text("Format", "格式"),
                            selection: $model.figureFormat,
                            options: [
                                ("pdf", "PDF"), ("png", "PNG"), ("svg", "SVG"), ("tiff", "TIFF"),
                            ])
                    }
                    FormRow(
                        language.text("Title, resolution", "标题、分辨率"),
                        help: language.text(
                            "The title the journal prints above the figure; the raster resolution, used by PNG and TIFF (0 keeps 300 dpi).",
                            "期刊在图上方印出的标题；栅格分辨率，供 PNG 与 TIFF 使用（0 保持 300 dpi）。")
                    ) {
                        HStack(spacing: 10) {
                            TextField(
                                language.text("Title (optional)", "标题（可选）"),
                                text: $model.figureTitle
                            )
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 260)
                            NumberStepper(
                                label: language.text("DPI", "DPI"),
                                value: $model.figureDPI, range: 0...1200, step: 50)
                            Text("dpi")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    FormRow(
                        language.text("Panel letters", "面板字母"),
                        help: language.text(
                            "Letter the figure's panels a b c, (a) (b) (c), A B C or (A) (B) (C), bold or plain; a figure that is panels c and d of a composite starts at c.",
                            "为图的面板标注 a b c、(a) (b) (c)、A B C 或 (A) (B) (C)，可粗体；作为拼图 c、d 面板的图可自 c 起。")
                    ) {
                        HStack(spacing: 10) {
                            ToggleChip(
                                text: model.figurePanelLetters
                                    ? "a b c" : language.text("None", "无"),
                                on: model.figurePanelLetters
                            ) { model.figurePanelLetters.toggle() }
                            if model.figurePanelLetters {
                                Segments(
                                    label: language.text("Style", "样式"),
                                    selection: $model.figurePanelStyle,
                                    options: [
                                        ("a", "a"), ("(a)", "(a)"), ("A", "A"), ("(A)", "(A)"),
                                    ])
                                ToggleChip(
                                    text: "Bold", on: model.figurePanelBold
                                ) { model.figurePanelBold.toggle() }
                                HStack(spacing: 4) {
                                    Text(language.text("From", "起始"))
                                        .font(.caption).foregroundStyle(.secondary)
                                    TextField("a", text: $model.figurePanelStart)
                                        .textFieldStyle(.roundedBorder)
                                        .frame(width: 40)
                                        .onChange(of: model.figurePanelStart) { _, typed in
                                            let single = String(typed.filter(\.isLetter).prefix(1))
                                            if model.figurePanelStart != single {
                                                model.figurePanelStart = single
                                            }
                                        }
                                }
                            }
                        }
                    }
                    FormRow(
                        language.text("Formulas", "化学式"),
                        help: language.text(
                            "Write chemical formulas as chemistry writes them (SO₄²⁻), or plain.",
                            "按化学写法排版化学式（SO₄²⁻），或保持普通文本。")
                    ) {
                        ToggleChip(
                            text: model.figureFormulas
                                ? "SO₄²⁻" : language.text("Plain", "普通"),
                            on: model.figureFormulas
                        ) { model.figureFormulas.toggle() }
                    }
                    FormRow(
                        language.text("Legend", "图例"),
                        help: language.text(
                            "Where every legend sits, its entries' columns, its text size and its frame; as drawn and 0 keep the figure's own.",
                            "每个图例的位置、条目列数、文字大小与边框；按原样与 0 保持图的原设置。")
                    ) {
                        HStack(spacing: 10) {
                            Picker(
                                language.text("Where", "位置"),
                                selection: $model.figureLegendLoc
                            ) {
                                Text(language.text("As drawn", "按原样")).tag("")
                                Text(language.text("Best", "最佳")).tag("best")
                                Text("Upper right").tag("upper right")
                                Text("Upper left").tag("upper left")
                                Text("Lower right").tag("lower right")
                                Text("Lower left").tag("lower left")
                            }
                            .labelsHidden()
                            .frame(maxWidth: 150)
                            NumberStepper(
                                label: language.text("Columns", "列数"),
                                value: $model.figureLegendColumns, range: 0...6)
                            Text(language.text("cols · 0 keeps", "列 · 0 保持"))
                                .font(.caption).foregroundStyle(.secondary)
                            DecimalField(
                                label: language.text("Text size", "字号"),
                                value: $model.figureLegendSize)
                            Text(language.text("pt · 0 guide", "pt · 0 指南"))
                                .font(.caption).foregroundStyle(.secondary)
                            Segments(
                                label: language.text("Frame", "边框"),
                                selection: $model.figureLegendFrame,
                                options: [
                                    ("keep", language.text("As drawn", "按原样")),
                                    ("on", language.text("Frame", "有框")),
                                    ("off", language.text("None", "无框")),
                                ])
                        }
                    }
                    FormRow(
                        language.text("Lines", "线条"),
                        help: language.text(
                            "The data lines' width and marker size; 0 keeps theirs. A line drawn without markers takes round ones when the size is raised.",
                            "数据线宽与点径；0 保持原样。未画点的线在调大点径后改为圆点。")
                    ) {
                        HStack(spacing: 10) {
                            DecimalField(
                                label: language.text("Line width", "线宽"),
                                value: $model.figureLineWidth)
                            Text(language.text("pt · 0 keeps", "pt · 0 保持"))
                                .font(.caption).foregroundStyle(.secondary)
                            DecimalField(
                                label: language.text("Marker size", "点径"),
                                value: $model.figureMarkerSize)
                            Text(language.text("pt · 0 keeps", "pt · 0 保持"))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    FormRow(
                        language.text("Ticks", "刻度"),
                        help: language.text(
                            "Every tick label's size and rotation; 0 size and an empty rotation keep the figure's own.",
                            "所有刻度标签的字号与旋转；字号 0 与空旋转保持图的原设置。")
                    ) {
                        HStack(spacing: 10) {
                            DecimalField(
                                label: language.text("Tick size", "刻度字号"),
                                value: $model.figureTickSize)
                            Text(language.text("pt · 0 keeps", "pt · 0 保持"))
                                .font(.caption).foregroundStyle(.secondary)
                            TextField(
                                language.text("Rotation", "旋转"),
                                text: $model.figureTickRotation
                            )
                            .textFieldStyle(.roundedBorder)
                            .monospacedDigit()
                            .frame(width: 72)
                            .accessibilityLabel(language.text("Tick rotation", "刻度旋转"))
                            Text(language.text("° · empty keeps", "° · 空保持"))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    FormRow(
                        language.text("Colour bar", "色标"),
                        help: language.text(
                            "Every colour bar to another side of its panel, and pinned to a width and height in millimetres; as drawn and 0 keep it where and as it was made.",
                            "把每个色标移到面板的另一侧，并可钉定为指定宽高的毫米尺寸；按原样与 0 保持原位置与尺寸。")
                    ) {
                        HStack(spacing: 10) {
                            Picker(
                                language.text("Colour bar", "色标"),
                                selection: $model.figureColorbarLoc
                            ) {
                                Text(language.text("As drawn", "按原样")).tag("")
                                Text(language.text("Right", "右")).tag("right")
                                Text(language.text("Left", "左")).tag("left")
                                Text(language.text("Top", "上")).tag("top")
                                Text(language.text("Bottom", "下")).tag("bottom")
                            }
                            .labelsHidden()
                            .frame(maxWidth: 150)
                            DecimalField(
                                label: language.text("Bar width", "色标宽"),
                                value: $model.figureColorbarWidth)
                            Text("mm")
                                .font(.caption).foregroundStyle(.secondary)
                            DecimalField(
                                label: language.text("Bar height", "色标高"),
                                value: $model.figureColorbarHeight)
                            Text(language.text("mm · 0 keeps", "mm · 0 保持"))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if model.effectiveFigureKind == "clusters" {
                        FormRow(
                            language.text("Cluster table", "聚类表格"),
                            help: language.text(
                                "Draw the per-cluster summary next to the cluster plot, as the journal figure shows it.",
                                "在聚类图旁绘制各簇汇总表，与期刊图一致。")
                        ) {
                            ToggleChip(
                                text: "--show-tsv", on: model.figureShowTSV
                            ) { model.figureShowTSV.toggle() }
                        }
                    }
                    if model.effectiveFigureKind == "shapley" {
                        // The signed mean shows which direction an effect
                        // runs; the default temporal σ shows how much it
                        // moves. They answer different questions.
                        FormRow(
                            language.text("Matrix", "矩阵"),
                            help: language.text(
                                "Temporal σ (the default) shows how much each effect varies; the signed mean shows which way it runs.",
                                "默认的时间 σ 显示效应波动幅度；带符号均值显示效应方向。")
                        ) {
                            ToggleChip(
                                text: model.figureShapleyMean
                                    ? "--stat mean" : "--stat std",
                                on: model.figureShapleyMean
                            ) { model.figureShapleyMean.toggle() }
                        }
                    }
                    Rule()
                    ActionRow(
                        title: language.text("Lay out the figure", "开始排版"),
                        symbol: "aspectratio",
                        hint: language.text(
                            "Runs as a job; the vector file carries the print size.",
                            "作为任务运行；矢量文件带印刷尺寸。"),
                        running: model.busy,
                        disabled: !model.canFigure
                    ) {
                        endEditing()
                        Task { await model.runFigure() }
                    }
                    if !model.figureReport.isEmpty {
                        MonoBlock(text: model.figureReport, maxHeight: 120, wraps: true)
                    }
                }
            }
            if let path = model.figurePath {
                Notice(
                    language.text("The figure is written", "图已生成"), message: path, tone: .good
                ) {
                    Button(language.text("Open", "打开")) {
                        NSWorkspace.shared.open(URL(fileURLWithPath: path))
                    }
                    .prominent()
                    Button(language.text("Show in Finder", "在访达中显示")) { revealInFinder(path) }
                }
            }
        }
    }

    /// The result-kind names shown in the print-figure picker.
    private func kindLabel(_ kind: String) -> String {
        switch kind {
        case "normalise": return language.text("Normalised series", "归一化序列")
        case "decomposition": return language.text("Decomposition", "分解")
        case "imputation": return language.text("Gap imputation", "缺失填补")
        case "clusters": return language.text("Air-mass clusters", "气团聚类")
        case "embedding": return language.text("Site embedding", "站点嵌入")
        case "attention": return language.text("Chronos-2 attention", "Chronos-2 注意力")
        case "pdp": return language.text("Partial dependence", "偏依赖")
        case "chronos-pdp": return language.text("Chronos-2 dependence", "Chronos-2 依赖")
        case "scm": return language.text("Synthetic control", "合成控制")
        case "honest-did": return language.text("HonestDiD bounds", "HonestDiD 区间")
        case "receptor-grid": return language.text("Transport source map", "传输源区地图")
        case "footprints": return language.text("Footprint inversion", "足迹反演")
        case "world-rollout": return language.text("World-model rollout", "世界模型轨迹")
        case "separability-landscape":
            return language.text("Separability landscape", "可分性景观")
        case "shapley": return language.text("Shapley interactions", "Shapley 交互")
        case "scm-event-study": return language.text("SCM event study", "合成控制事件研究")
        case "scm-placebo": return language.text("SCM placebo bands", "合成控制安慰剂带")
        case "scm-uncertainty":
            return language.text("SCM uncertainty bands", "合成控制不确定性带")
        case "jepa-anomalies": return language.text("JEPA anomaly strip", "JEPA 异常带")
        case "polar": return language.text("Polar plot", "极坐标图")
        case "roses": return language.text("Wind and pollution roses", "风玫瑰与污染玫瑰")
        case "cycles": return language.text("Cycle profiles", "周期曲线")
        case "series": return language.text("Series", "序列曲线")
        default: return kind
        }
    }
}

// MARK: - Methods

struct MethodsPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if model.methodsText.isEmpty {
                EmptyCard(
                    language.text("No Methods paragraph yet", "还没有方法学段落"),
                    symbol: Panel.methods.symbol,
                    message: language.text(
                        "Describes the model and the normalisation settings chosen on Model, in words fit for a paper.",
                        "依据“模型”页所选的拟合与归一化设置，生成可写进论文的描述。")
                ) {
                    writeButton.prominent().controlSize(.large)
                }
            } else {
                PanelBar {
                    writeButton
                    Spacer(minLength: 0)
                    CopyButton(
                        text: model.methodsText, label: language.text("Copy", "复制"),
                        copiedLabel: language.text("Copied", "已复制"))
                }
                Card(language.text("Methods", "方法学")) {
                    Text(model.methodsText)
                        .font(.body)
                        .lineSpacing(5)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: 760, alignment: .leading)
                }
            }
        }
    }

    private var writeButton: some View {
        Button {
            Task { await model.buildMethods() }
        } label: {
            Label(language.text("Write the paragraph", "生成段落"), systemImage: "text.quote")
        }
        .disabled(model.target.isEmpty)
    }
}

// MARK: - Jobs

struct JobsPanel: View {
    @Bindable var model: AppModel
    @State private var chosen: JobStatus.ID?

    private var language: Language { model.language }

    private var selected: JobStatus? {
        model.jobs.first { $0.id == chosen }
            ?? model.jobs.first { $0.id == model.job?.id }
            ?? model.jobs.first
    }

    var body: some View {
        FixedPage {
            PanelBar {
                Button {
                    Task { await model.refreshJobs() }
                } label: {
                    Label(language.text("Refresh", "刷新"), systemImage: "arrow.clockwise")
                }
                if let folder = model.info?.jobs, !folder.isEmpty {
                    Button {
                        revealInFinder(folder)
                    } label: {
                        Label(language.text("Jobs folder", "任务目录"), systemImage: "folder")
                    }
                }
                Button {
                    NormetFileActions.saveScriptDialog(model)
                } label: {
                    Label(language.text("Save as Script…", "保存为脚本…"), systemImage: "terminal")
                }
                .disabled(model.jobs.isEmpty)
                if let script = model.scriptPath {
                    PathChip(
                        path: script,
                        revealLabel: language.text("Show in Finder", "在访达中显示"))
                    .help(
                        language.text(
                            "\(model.scriptCount) finished command(s) written",
                            "已写入 \(model.scriptCount) 条已完成命令"))
                }
                Spacer(minLength: 0)
                Text(
                    language.text(
                        model.jobs.count == 1 ? "1 job" : "\(model.jobs.count) jobs",
                        "\(model.jobs.count) 个任务")
                )
                .font(.callout)
                .foregroundStyle(.secondary)
            }
            if model.jobs.isEmpty {
                EmptyCard(
                    language.text("No jobs yet", "还没有任务"), symbol: Panel.jobs.symbol,
                    message: language.text(
                        "Every fit runs as a job and keeps its files; they are listed here.",
                        "每次拟合都作为任务运行并保留输出文件，会列在这里。"))
            } else {
                Table(model.jobs, selection: $chosen) {
                    TableColumn(language.text("Job", "任务")) {
                        Text($0.label.isEmpty ? $0.id : $0.label).fontWeight(.medium)
                    }
                    .width(min: 120, ideal: 160)
                    TableColumn(language.text("State", "状态")) {
                        Pill(text: $0.state, tone: Tone(jobState: $0.state))
                    }
                    .width(min: 100, ideal: 120)
                    TableColumn(language.text("Time", "耗时")) {
                        Text(DurationText.short($0.elapsed)).monospacedDigit()
                    }
                    .width(min: 90, ideal: 110)
                    TableColumn("ID") {
                        Text($0.id).font(.caption.monospaced()).foregroundStyle(.secondary)
                    }
                }
                .surface(clipped: true)
                .frame(minHeight: 180)
                if let job = selected {
                    JobDetail(job: job, language: language)
                }
            }
        }
        .task { await model.refreshJobs() }
    }
}

/// The chosen job: its command, the files it wrote, and its last lines.
struct JobDetail: View {
    let job: JobStatus
    let language: Language

    var body: some View {
        Card(
            job.label.isEmpty ? job.id : job.label, subtitle: job.id
        ) {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    if !job.command.isEmpty {
                        Text(job.command)
                            .font(.callout.monospaced())
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .well()
                    }
                    if !job.files.isEmpty {
                        Flow(spacing: 6) {
                            ForEach(job.files, id: \.self) { file in
                                PathChip(
                                    path: file,
                                    revealLabel: language.text("Show in Finder", "在访达中显示"))
                            }
                        }
                    }
                    let tail = job.tail.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !tail.isEmpty {
                        MonoBlock(text: tail, maxHeight: 130, wraps: true)
                    }
                }
            }
            .frame(maxHeight: 220)
        } accessory: {
            HStack(spacing: 8) {
                Pill(text: job.state, tone: Tone(jobState: job.state))
                Button(language.text("Show folder", "打开目录")) { revealInFinder(job.folder) }
                    .disabled(job.folder.isEmpty)
            }
        }
    }
}

// MARK: - Settings

struct SettingsPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(language.text("Interface", "界面")) {
                FormRow(language.text("Language", "语言")) {
                    Segments(
                        label: language.text("Language", "语言"),
                        selection: $model.languageChoice,
                        options: LanguageChoice.allCases.map { ($0, $0.title(language)) })
                }
                FormRow(language.text("Appearance", "外观")) {
                    Segments(
                        label: language.text("Appearance", "外观"),
                        selection: $model.appearance,
                        options: AppearanceChoice.allCases.map { ($0, $0.title(language)) })
                }
            }
            Card(
                language.text("Engine", "引擎"),
                subtitle: language.text(
                    "Every number comes from the Python engine in this checkout.",
                    "所有数值都来自该代码目录中的 Python 引擎。")
            ) {
                FormRow(language.text("Repository", "代码目录")) {
                    TextField(language.text("Path to normet-py", "normet-py 路径"), text: $model.enginePath)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 460)
                        .onSubmit { Task { await model.connect() } }
                }
                ValueRow(label: "normet", value: model.info?.version ?? "—")
                ValueRow(label: "Python", value: model.info?.python ?? "—")
                ValueRow(label: language.text("Jobs", "任务目录"), value: model.info?.jobs ?? "—", mono: true)
                FormRow(
                    language.text("YAML config", "YAML 配置"),
                    help: language.text(
                        "A config file every config-taking job reads before the page's own settings, which take precedence. Leave empty to send none.",
                        "每个支持配置的任务在页面设置之前读取的配置文件，页面设置优先。留空则不发送。")
                ) {
                    HStack(spacing: 8) {
                        TextField(
                            language.text("Path to a .yaml file", "YAML 文件路径"),
                            text: $model.configPath
                        )
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 360)
                        Button(language.text("Choose…", "选择…")) {
                            let yaml = UTType(filenameExtension: "yaml") ?? .data
                            if let path = chooseFile([yaml, .data]) {
                                model.configPath = path
                            }
                        }
                    }
                }
                Rule()
                HStack(spacing: 10) {
                    Button {
                        Task { await model.connect() }
                    } label: {
                        Label(language.text("Reconnect", "重新连接"), systemImage: "arrow.clockwise")
                    }
                    .prominent()
                    .disabled(model.connecting)
                    if let jobs = model.info?.jobs, !jobs.isEmpty {
                        Button(language.text("Show jobs folder", "打开任务目录")) {
                            revealInFinder(jobs)
                        }
                    }
                }
            } accessory: {
                if model.connecting {
                    Pill(text: language.text("Connecting", "连接中"), tone: .accent)
                } else if model.info != nil {
                    Pill(text: language.text("Connected", "已连接"), tone: .good)
                } else {
                    Pill(text: language.text("Offline", "离线"), tone: .warning)
                }
            }
            Card(language.text("About", "关于")) {
                HStack(spacing: 14) {
                    IconTile(symbol: "wind", size: 42)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Normet \(NormetAppInfo.shortVersion)").font(.headline)
                        Text(
                            language.text(
                                "Normalisation, source decomposition, synthetic control and separable world-model diagnostics.",
                                "归一化、排放因子分解、合成控制与可分离世界模型诊断。")
                        )
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 0)
                }
            }
        }
    }
}

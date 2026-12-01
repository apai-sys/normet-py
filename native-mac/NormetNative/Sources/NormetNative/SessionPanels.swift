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
            Card(language.text("Language", "语言")) {
                FormRow(language.text("Interface", "界面语言")) {
                    Segments(
                        label: language.text("Language", "语言"), selection: $model.language,
                        options: Language.allCases.map { ($0, $0.label) })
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

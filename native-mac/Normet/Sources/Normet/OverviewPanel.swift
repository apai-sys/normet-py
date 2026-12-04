import SwiftUI

/// The front page: what is open, how far the analysis has come, and what the last
/// jobs left behind. With nothing open, the ways to open something.
struct OverviewPanel: View {
    @Bindable var model: AppModel

    var body: some View {
        Page {
            header
            if let table = model.table {
                tableCard(table)
                workflowCard
            } else {
                startCard
                if !model.examples.isEmpty { examplesCard }
            }
            if !recent.isEmpty { recentCard }
        }
        .task(id: model.info?.version) { await model.refreshJobs() }
    }

    private var language: Language { model.language }

    private var header: some View {
        HStack(spacing: 14) {
            IconTile(symbol: "wind", size: 42)
            VStack(alignment: .leading, spacing: 3) {
                Text(
                    model.table == nil
                        ? language.text("Normalise an air-quality record", "对空气质量记录做归一化")
                        : language.text("Current analysis", "当前分析")
                )
                .font(.title2.weight(.semibold))
                Text(
                    model.table.map { $0.source }
                        ?? language.text(
                            "Open a table, train a model, and normalise the series.",
                            "打开数据表、训练模型，对序列做归一化。")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
            }
            Spacer(minLength: 0)
        }
    }

    // MARK: With a table

    private func tableCard(_ table: TableSummary) -> some View {
        Card(language.text("The table", "数据表")) {
            TileGrid {
                StatTile(label: language.text("Rows", "行数"), value: table.rows.formatted())
                StatTile(
                    label: language.text("Columns", "列数"), value: "\(table.columns.count)")
                StatTile(
                    label: language.text("From", "起"),
                    value: table.start.map { String($0.prefix(10)) } ?? "—")
                StatTile(
                    label: language.text("To", "止"),
                    value: table.end.map { String($0.prefix(10)) } ?? "—")
                StatTile(
                    label: language.text("Target", "目标"),
                    value: model.target.isEmpty ? "—" : model.target)
                StatTile(
                    label: language.text("Covariates", "协变量"),
                    value: "\(model.covariateList.count)",
                    detail: model.covariateList.joined(separator: ", "))
            }
        }
    }

    private struct Step: Identifiable {
        let id: Panel
        let title: String
        let detail: String
        let done: Bool
    }

    private var steps: [Step] {
        let done = model.completed
        return [
            Step(
                id: .data, title: language.text("Data", "数据"),
                detail: language.text(
                    "Check the columns, their roles and gaps", "检查列、角色与缺失"),
                done: model.table != nil),
            Step(
                id: .model, title: language.text("Train model", "训练模型"),
                detail: language.text(
                    "Choose the variables and the parameters, then fit",
                    "选择变量与参数，拟合模型"),
                done: done.contains("train") || done.contains("world-model")
                    || model.normalisation?.engine == "dml"),
            Step(
                id: .normalise, title: language.text("Normalise", "归一化"),
                detail: language.text(
                    "Resample the chosen variables and average the predictions",
                    "对所选变量重采样并对预测取平均"),
                done: done.contains("normalise") || done.contains("world-model")),
            Step(
                id: .decompose, title: language.text("Decompose", "因子分解"),
                detail: language.text(
                    "Attribute the signal to emissions or to meteorology",
                    "把信号归因到排放或气象"),
                done: done.contains("decompose")),
            Step(
                id: .trend, title: language.text("Trend", "趋势"),
                detail: language.text(
                    "Test the normalised series for a trend", "检验归一化序列的趋势"),
                done: done.contains("trend")),
            Step(
                id: .events, title: language.text("Events", "异常事件"),
                detail: language.text(
                    "Flag unusual episodes in the normalised series", "标记归一化序列中的异常时段"),
                done: done.contains("events")),
            Step(
                id: .methods, title: language.text("Methods", "方法学"),
                detail: language.text(
                    "Write the paragraph for the paper", "生成论文用的方法学段落"),
                done: !model.methodsText.isEmpty),
        ]
    }

    private var workflowCard: some View {
        let steps = self.steps
        let next = steps.first { !$0.done }
        return Card(
            language.text("Workflow", "工作流"),
            subtitle: next.map {
                language.text("Next: \($0.title)", "下一步：\($0.title)")
            } ?? language.text("Every step has run on this table.", "各步骤均已在此表上运行。")
        ) {
            VStack(spacing: 0) {
                ForEach(Array(steps.enumerated()), id: \.element.id) { index, step in
                    if index > 0 { Rule().padding(.leading, 44) }
                    OverviewRow(
                        symbol: step.done ? "checkmark" : step.id.symbol,
                        color: step.done ? Theme.good : Theme.accent,
                        title: step.title,
                        detail: step.detail,
                        trailing: step.done ? language.text("Done", "完成") : ""
                    ) {
                        model.panel = step.id
                    }
                }
            }
        }
    }

    // MARK: Without one

    private var startCard: some View {
        EmptyCard(
            language.text("No table yet", "还没有表格"),
            symbol: "tablecells",
            message: language.text(
                "Open a CSV, Excel or Parquet table with a date column, or drop one on the window.",
                "打开带日期列的 CSV、Excel 或 Parquet 表格，或直接拖到窗口上。")
        ) {
            HStack(spacing: 10) {
                Button {
                    NormetFileActions.openDialog(model)
                } label: {
                    Label(language.text("Open a table…", "打开表格…"), systemImage: "folder")
                }
                .prominent()
                .controlSize(.large)
                Button {
                    model.panel = .dataStudio
                } label: {
                    Label(language.text("Fetch weather", "获取气象"), systemImage: "cloud.sun")
                }
                .controlSize(.large)
            }
        }
    }

    private var examplesCard: some View {
        Card(
            language.text("Examples", "示例数据"),
            subtitle: language.text(
                "Bundled records to try the workflow on.", "内置记录，用来走一遍工作流。")
        ) {
            VStack(spacing: 0) {
                ForEach(Array(model.examples.enumerated()), id: \.element.id) { index, example in
                    if index > 0 { Rule().padding(.leading, 44) }
                    OverviewRow(
                        symbol: "tablecells", title: example.title, detail: example.about
                    ) {
                        Task { await model.load(example: example.key) }
                    }
                }
            }
        }
    }

    // MARK: Recent jobs

    private var recent: [JobStatus] { Array(model.jobs.prefix(4)) }

    private var recentCard: some View {
        Card(language.text("Recent jobs", "最近任务")) {
            VStack(spacing: 0) {
                ForEach(Array(recent.enumerated()), id: \.element.id) { index, job in
                    if index > 0 { Rule() }
                    HStack(spacing: 10) {
                        Pill(text: job.state, tone: Tone(jobState: job.state))
                        VStack(alignment: .leading, spacing: 2) {
                            Text(job.label.isEmpty ? job.id : job.label).fontWeight(.medium)
                            Text(job.command)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                        Spacer(minLength: 8)
                        Text(DurationText.short(job.elapsed))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Button {
                            revealInFinder(job.folder)
                        } label: {
                            Image(systemName: "folder")
                        }
                        .buttonStyle(.borderless)
                        .help(language.text("Show in Finder", "在访达中显示"))
                        .accessibilityLabel(language.text("Show in Finder", "在访达中显示"))
                    }
                    .padding(.vertical, 8)
                }
            }
        } accessory: {
            Button(language.text("All jobs", "全部任务")) { model.panel = .jobs }
                .buttonStyle(.link)
        }
    }
}

/// A line that leads somewhere: a tile, what it is, and a chevron; washed on hover.
struct OverviewRow: View {
    let symbol: String
    var color: Color = Theme.accent
    let title: String
    let detail: String
    var trailing: String = ""
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 12) {
                IconTile(symbol: symbol, size: 32, color: color)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).fontWeight(.medium)
                    if !detail.isEmpty {
                        Text(detail)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                }
                Spacer(minLength: 8)
                if !trailing.isEmpty {
                    Text(trailing)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.tertiary)
            }
            .padding(.vertical, 8)
            .padding(.horizontal, 6)
            .contentShape(Rectangle())
            .background(
                hovering ? Theme.hover : Color.clear,
                in: RoundedRectangle(cornerRadius: Theme.controlRadius))
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
    }
}

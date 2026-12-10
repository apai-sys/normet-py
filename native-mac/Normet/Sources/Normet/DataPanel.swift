import Charts
import SwiftUI

/// The table the window works on: its size and span, each column's role and gaps,
/// the first rows, and the engine's own reading of it.
struct DataPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            bar
            if let table = model.table {
                summary(table)
                record(table)
                workingTable(table)
                columns(table)
                cycles(table)
                wind(table)
                statistics
                screening(table)
                lagStructure(table)
                imputation(table)
                if !table.preview.isEmpty {
                    Card(
                        language.text("First rows", "前几行"),
                        subtitle: language.text(
                            "\(table.preview.count) of \(table.rows.formatted())",
                            "共 \(table.rows.formatted()) 行，显示前 \(table.preview.count) 行")
                    ) {
                        PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                    }
                }
                if !model.tableReading.isEmpty {
                    Card(language.text("The engine's reading", "引擎的解读")) {
                        MonoBlock(text: model.tableReading)
                    } accessory: {
                        CopyButton(
                            text: model.tableReading,
                            label: language.text("Copy", "复制"),
                            copiedLabel: language.text("Copied", "已复制"))
                    }
                }
            } else {
                EmptyCard(
                    language.text("No table yet", "还没有表格"),
                    symbol: "tablecells",
                    message: language.text(
                        "Open a CSV, Excel or Parquet table, or pick one of the bundled "
                            + "examples — MY1 is a London kerbside record with its meteorology.",
                        "打开 CSV、Excel 或 Parquet 表格，或选择内置示例——MY1 是带气象的伦敦路边站记录。")
                ) {
                    openButton.prominent().controlSize(.large)
                }
            }
        }
    }

    private var openButton: some View {
        Button {
            NormetFileActions.openDialog(model)
        } label: {
            Label(language.text("Open a table…", "打开表格…"), systemImage: "folder")
        }
    }

    private var bar: some View {
        PanelBar {
            openButton
            Menu {
                ForEach(model.examples) { example in
                    Button(example.title) { Task { await model.load(example: example.key) } }
                }
            } label: {
                Label(language.text("Examples", "示例"), systemImage: "sparkles.rectangle.stack")
            }
            .fixedSize()
            .disabled(model.examples.isEmpty)
            Spacer(minLength: 0)
            if let path = model.tablePath {
                PathChip(path: path, revealLabel: language.text("Show in Finder", "在访达中显示"))
            }
        }
    }

    private func summary(_ table: TableSummary) -> some View {
        Card {
            TileGrid {
                StatTile(label: language.text("Rows", "行数"), value: table.rows.formatted())
                StatTile(label: language.text("Columns", "列数"), value: "\(table.columns.count)")
                StatTile(
                    label: language.text("From", "起"),
                    value: table.start.map { String($0.prefix(10)) } ?? "—",
                    detail: table.start.map { String($0.dropFirst(11)) } ?? "")
                StatTile(
                    label: language.text("To", "止"),
                    value: table.end.map { String($0.prefix(10)) } ?? "—",
                    detail: table.end.map { String($0.dropFirst(11)) } ?? "")
                StatTile(
                    label: language.text("Targets", "目标列"),
                    value: "\(table.targetFields.count)",
                    detail: table.targetFields.map(\.name).joined(separator: ", "))
                StatTile(
                    label: language.text("Meteorology", "气象列"),
                    value: "\(table.metFields.count)",
                    detail: table.metFields.map(\.name).joined(separator: ", "))
            }
            FormRow(
                language.text("Timestamp column", "时间戳列"),
                help: language.text(
                    "The column the engine reads timestamps from. Automatic takes date, datetime, timestamp or time, in that order; jobs pass it to the CLI when it is not `date`.",
                    "引擎读取时间戳的列。自动模式按 date、datetime、timestamp、time 的顺序取用；不是 `date` 时任务会把它传给 CLI。")
            ) {
                Picker(
                    language.text("Timestamp column", "时间戳列"), selection: $model.dateColumn
                ) {
                    Text(language.text("Automatic", "自动")).tag("")
                    ForEach(table.columns, id: \.self) { name in
                        Text(name).tag(name)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
            }
        }
    }

    /// The chosen column over the whole table: the Qt data tab's Overview,
    /// reduced to the points a chart can draw.
    private func record(_ table: TableSummary) -> some View {
        Card(
            language.text("The record", "序列"),
            subtitle: language.text(
                "The chosen variable over the whole table, reduced to what the chart can show.",
                "所选变量在整张表上的时间序列，按绘图预算压缩。")
        ) {
            let choices = table.numericFields.map(\.name)
            if choices.isEmpty {
                Text(language.text("No numeric column to draw.", "没有可绘制的数值列。"))
                    .foregroundStyle(.secondary)
            } else {
                FormRow(language.text("Time series of", "时间序列变量")) {
                    Picker(
                        language.text("Time series of", "时间序列变量"),
                        selection: $model.cycleColumn
                    ) {
                        ForEach(choices, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 240)
                }
                if let series = model.recordSeries, series.columns[model.cycleColumn] != nil {
                    SeriesChart(
                        payload: series, names: [model.cycleColumn], language: language)
                    Text(
                        language.text(
                            "\(series.shown.formatted()) of \(series.rows.formatted()) rows drawn",
                            "绘制 \(series.shown.formatted()) / \(series.rows.formatted()) 行")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
        }
        .task(id: model.cycleColumn) { await model.loadRecord() }
    }

    /// Attach a meteorology table, and leave spans of the record out of every step.
    private func workingTable(_ table: TableSummary) -> some View {
        Card(
            language.text("Working table", "工作表"),
            subtitle: language.text(
                "Attach meteorology by timestamp, join trajectory features, and leave spans out of every step.",
                "按时间戳附加气象、并入轨迹特征，并把指定时段从所有步骤中排除。")
        ) {
            HStack(spacing: 10) {
                Button {
                    NormetFileActions.attachMetDialog(model)
                } label: {
                    Label(
                        language.text("Attach meteorology…", "附加气象…"),
                        systemImage: "link.badge.plus")
                }
                .disabled(model.sourcePath == nil || model.busy)
                Menu {
                    Button(language.text("Physics features", "物理特征")) {
                        Task { await model.runMetFeatures(includeMemory: false, includeStability: false) }
                    }
                    Button(language.text("Physics and memory features", "物理与记忆特征")) {
                        Task { await model.runMetFeatures(includeMemory: true, includeStability: false) }
                    }
                    Divider()
                    Button(
                        language.text(
                            "Physics + nocturnal stability & HDD proxies",
                            "物理特征 + 夜间稳定度与供暖代理（HDD）")
                    ) {
                        Task { await model.runMetFeatures(includeMemory: false, includeStability: true) }
                    }
                    Button(
                        language.text(
                            "Physics + memory + stability & HDD proxies",
                            "全量：物理 + 记忆 + 稳定度与供暖代理")
                    ) {
                        Task { await model.runMetFeatures(includeMemory: true, includeStability: true) }
                    }
                } label: {
                    Label(
                        language.text("Add met features", "添加气象特征"),
                        systemImage: "function")
                }
                .fixedSize()
                .disabled(model.sourcePath == nil || model.busy)
                Button {
                    if let path = chooseFile([.commaSeparatedText, .data]) {
                        Task { await model.joinTrajectoryFeatures(path: path) }
                    }
                } label: {
                    Label(
                        language.text("Join trajectory features…", "并入轨迹特征…"),
                        systemImage: "point.topleft.down.curvedto.point.bottomright.up")
                }
                .disabled(model.sourcePath == nil || model.busy)
                Spacer(minLength: 0)
                if let appended = model.metAttachment {
                    Text(
                        language.text(
                            "\(appended.fileName): \(appended.matched.formatted()) of "
                                + "\(appended.rows.formatted()) timestamps matched "
                                + "(\(String(format: "%.0f", appended.coverage * 100)) %)",
                            "\(appended.fileName)：匹配 \(appended.matched.formatted()) / "
                                + "\(appended.rows.formatted()) 个时间戳 "
                                + "(\(String(format: "%.0f", appended.coverage * 100)) %)")
                    )
                    .font(.callout)
                    .foregroundStyle(.secondary)
                }
            }
            if let joined = model.trajectoryJoin {
                Text(
                    language.text(
                        "\(joined.fileName): \(joined.added.count) trajectory column(s) joined "
                            + "on \(joined.matched.formatted()) of \(joined.rows.formatted()) rows "
                            + "(\(String(format: "%.0f", joined.coverage * 100)) %)",
                        "\(joined.fileName)：\(joined.added.count) 个轨迹列并入 "
                            + "\(joined.matched.formatted()) / \(joined.rows.formatted()) 行 "
                            + "(\(String(format: "%.0f", joined.coverage * 100)) %)")
                )
                .font(.callout)
                .foregroundStyle(.secondary)
            }
            HStack(spacing: 8) {
                TextField(
                    language.text("Group column", "分组列"),
                    text: $model.metFeatureGroup
                )
                .textFieldStyle(.roundedBorder)
                .font(.callout.monospaced())
                .frame(maxWidth: 150)
                Text(language.text("residence", "滞留"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                DecimalField(
                    label: language.text("Residence time, hours", "滞留时间（小时）"),
                    value: $model.metFeatureTau)
                Text("h")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Segments(
                    label: language.text("Temperature unit", "温度单位"),
                    selection: $model.metFeatureTempUnit,
                    options: [
                        ("auto", language.text("auto", "自动")),
                        ("C", "°C"), ("K", "K"),
                    ])
            }
            if let features = model.featureAddition, !features.added.isEmpty {
                Text(
                    language.text(
                        "Features added: \(features.added.joined(separator: ", "))",
                        "已添加特征：\(features.added.joined(separator: "、"))")
                )
                .font(.callout)
                .foregroundStyle(.secondary)
            }
            if model.numericColumns.count >= 2 {
                Rule()
                DisclosureGroup(
                    language.text(
                        "Calibrate meteorological errors (EIV Regression Calibration)",
                        "校准气象测量误差（EIV 回归校准）")
                ) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 10) {
                            Picker(
                                language.text("Noisy", "含噪列"),
                                selection: $model.calMetColumn
                            ) {
                                Text("—").tag("")
                                ForEach(model.numericColumns, id: \.self) { Text($0).tag($0) }
                            }
                            .pickerStyle(.menu)
                            .fixedSize()
                            Picker(
                                language.text("Reference", "真值参照列"),
                                selection: $model.calRefColumn
                            ) {
                                Text("—").tag("")
                                ForEach(model.numericColumns, id: \.self) { Text($0).tag($0) }
                            }
                            .pickerStyle(.menu)
                            .fixedSize()
                            ToggleChip(
                                text: language.text("Log-positive", "对数正值"),
                                on: model.calLogPositive
                            ) { model.calLogPositive.toggle() }
                            ToggleChip(
                                text: language.text("Replace", "原地替换"),
                                on: model.calReplace
                            ) { model.calReplace.toggle() }
                            Spacer(minLength: 0)
                            Button(language.text("Calibrate", "运行校准")) {
                                Task { await model.runCalibrateMet() }
                            }
                            .disabled(model.calibrateMetParams() == nil || model.busy)
                        }
                        if !model.calSummaryText.isEmpty {
                            MonoBlock(text: model.calSummaryText)
                        }
                    }
                    .padding(.top, 6)
                }
                DisclosureGroup(
                    language.text(
                        "Fuse latent BLH (Zero-Sonde RTS Kalman)",
                        "零探空潜变量 BLH 融合（RTS 卡尔曼）")
                ) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 10) {
                            Picker(
                                language.text("BLH", "BLH 列"),
                                selection: $model.fuseBlhColumn
                            ) {
                                Text("—").tag("")
                                ForEach(model.numericColumns, id: \.self) { Text($0).tag($0) }
                            }
                            .pickerStyle(.menu)
                            .fixedSize()
                            Picker(
                                language.text("WS", "风速"),
                                selection: $model.fuseWsColumn
                            ) {
                                Text("—").tag("")
                                ForEach(model.numericColumns, id: \.self) { Text($0).tag($0) }
                            }
                            .pickerStyle(.menu)
                            .fixedSize()
                            Picker(
                                language.text("Temp", "温度"),
                                selection: $model.fuseTempColumn
                            ) {
                                Text("—").tag("")
                                ForEach(model.numericColumns, id: \.self) { Text($0).tag($0) }
                            }
                            .pickerStyle(.menu)
                            .fixedSize()
                            Text("τ")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            DecimalField(
                                label: language.text("Kalman tau, hours", "卡尔曼时标（小时）"),
                                value: $model.fuseKalmanTau)
                            Text("h")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            ToggleChip(
                                text: language.text("Replace", "原地替换"),
                                on: model.fuseReplace
                            ) { model.fuseReplace.toggle() }
                            Spacer(minLength: 0)
                            Button(language.text("Fuse BLH", "运行融合")) {
                                Task { await model.runFuseBlh() }
                            }
                            .disabled(model.fuseBlhParams() == nil || model.busy)
                        }
                        if !model.fuseSummaryText.isEmpty {
                            MonoBlock(text: model.fuseSummaryText)
                        }
                    }
                    .padding(.top, 6)
                }
            }
            Rule()
            VStack(alignment: .leading, spacing: 8) {
                Text(language.text("Leave spans out", "排除时段"))
                    .fontWeight(.medium)
                ZStack(alignment: .topLeading) {
                    TextEditor(text: $model.exclusionText)
                        .font(.callout.monospaced())
                        .scrollContentBackground(.hidden)
                        .padding(6)
                    if model.exclusionText.isEmpty {
                        Text("2024-01-01 .. 2024-01-31\n2024-06-01")
                            .font(.callout.monospaced())
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .allowsHitTesting(false)
                    }
                }
                .frame(height: 74)
                .well()
                Text(
                    language.text(
                        "One span per line, a .. b. A date alone means its whole day; blank "
                            + "lines and # comments are ignored. Applying writes a copy of the "
                            + "table without those rows, and every later step reads the copy.",
                        "每行一个时段，写作 a .. b；只写日期表示整天；空行和 # 注释忽略。"
                            + "应用后会写出一份去掉这些行的表格副本，之后所有步骤都读取该副本。")
                )
                .font(.caption)
                .foregroundStyle(Theme.mutedText)
                HStack(spacing: 8) {
                    Button(language.text("Apply", "应用")) {
                        Task { await model.applyExclusions() }
                    }
                    .disabled(model.busy || (model.exclusionLinesAreEmpty && model.exclusionSpans.isEmpty))
                    Button(language.text("Clear", "清除")) {
                        Task { await model.clearExclusions() }
                    }
                    .disabled(
                        model.busy || (model.exclusionLinesAreEmpty && model.exclusionSpans.isEmpty))
                    Spacer(minLength: 0)
                    Text(leftOutText)
                        .font(.callout.monospacedDigit())
                        .foregroundStyle(model.rowsLeftOut > 0 ? Theme.warning : .secondary)
                }
                if !model.exclusionSpans.isEmpty {
                    LazyVGrid(
                        columns: [GridItem(.adaptive(minimum: 200), alignment: .leading)],
                        alignment: .leading, spacing: 6
                    ) {
                        ForEach(model.exclusionSpans) { span in
                            Chip(text: span.text, symbol: "calendar.badge.minus")
                        }
                    }
                }
            }
        }
    }

    private var leftOutText: String {
        let rows = model.rowsLeftOut
        if rows > 0 {
            return language.text(
                "\(rows.formatted()) rows left out", "已排除 \(rows.formatted()) 行")
        }
        if !model.exclusionSpans.isEmpty {
            return language.text("No row falls in the spans", "时段内没有数据行")
        }
        return ""
    }

    private func columns(_ table: TableSummary) -> some View {
        Card(
            language.text("Columns", "列"),
            subtitle: language.text(
                "The roles are the engine's; Model decides what is fitted.",
                "角色由引擎判定；实际参与拟合的列在“模型”页选择。")
        ) {
            Table(table.fields) {
                TableColumn(language.text("Column", "列")) {
                    Text($0.name).font(.body.monospaced())
                }
                TableColumn(language.text("Role", "角色")) { field in
                    RoleLabel(role: field.role, language: language)
                }
                TableColumn(language.text("Missing", "缺失")) { field in
                    MissingLabel(missing: field.missing, rows: table.rows)
                }
                TableColumn(language.text("Range", "范围")) { field in
                    Text(range(field)).monospacedDigit().foregroundStyle(.secondary)
                }
            }
            .frame(height: min(CGFloat(table.fields.count), 14) * 24 + 32)
            .clipShape(RoundedRectangle(cornerRadius: Theme.controlRadius))
            .overlay {
                RoundedRectangle(cornerRadius: Theme.controlRadius)
                    .strokeBorder(Theme.hairline)
            }
        }
    }

    private func range(_ field: FieldSummary) -> String {
        guard let low = field.minimum, let high = field.maximum else { return "—" }
        return String(format: "%.3g … %.3g", low, high)
    }

    /// The chosen variable averaged over each cycle the record can show.
    private func cycles(_ table: TableSummary) -> some View {
        Card(
            language.text("Cycles", "周期"),
            subtitle: language.text(
                "The mean by hour of day, day of week and month, with its 95 % confidence band.",
                "按一天中的小时、星期与月份求平均，附 95 % 置信带。")
        ) {
            let choices = table.numericFields.map(\.name)
            if choices.isEmpty {
                Text(language.text("No numeric column to average.", "没有可平均的数值列。"))
                    .foregroundStyle(.secondary)
            } else {
                FormRow(language.text("Cycles of", "周期变量")) {
                    Picker(language.text("Cycles of", "周期变量"), selection: $model.cycleColumn) {
                        ForEach(choices, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 240)
                }
                if model.cycleProfiles.isEmpty {
                    Text(
                        language.text(
                            "The record's time step shows no cycle.",
                            "该记录的时间步长看不出周期。")
                    )
                    .foregroundStyle(.secondary)
                } else {
                    ForEach(model.cycleProfiles) { profile in
                        ProfileChart(profile: profile)
                    }
                }
            }
        }
        .task(id: model.cycleColumn) { await model.loadCycles() }
    }

    /// The Qt Data tab's Wind page: how often the wind blows from each
    /// direction by speed, the same cut by the chosen value's concentration,
    /// and the value's mean by direction and speed -- one read of the table.
    private func wind(_ table: TableSummary) -> some View {
        Card(
            language.text("Wind", "风况"),
            subtitle: language.text(
                "How often the wind blows from each direction by speed, the same cut by the "
                    + "chosen value's concentration, and its mean by direction and speed.",
                "按风速分层的风向频率、按所选数值浓度分层的风向频率，以及按风向与风速分组的均值。")
        ) {
            let choices = table.numericFields.map(\.name)
            if choices.isEmpty {
                Text(language.text("No numeric column to plot.", "没有可绘制的数值列。"))
                    .foregroundStyle(.secondary)
            } else {
                FormRow(language.text("Variable", "数值")) {
                    Picker(language.text("Variable", "数值"), selection: $model.polarValue) {
                        ForEach(choices, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 240)
                }
                if let view = model.windView, view.hasWind {
                    if let speed = view.speed {
                        RoseChart(
                            rose: speed, language: language,
                            title: language.text("Wind rose", "风玫瑰"),
                            unit: "m/s")
                    }
                    if let pollution = view.pollution {
                        RoseChart(
                            rose: pollution, language: language,
                            title: language.text("Pollution rose", "污染玫瑰"),
                            unit: model.polarValue)
                    }
                    if let polar = view.polar {
                        WindRose(payload: polar, language: language, unit: model.polarValue)
                    }
                    if view.derived {
                        Text(
                            language.text(
                                "Wind speed and direction made from u10 and v10.",
                                "风速与风向由 u10 与 v10 推得。")
                        )
                        .font(.caption).foregroundStyle(.secondary)
                    }
                } else if model.windView != nil {
                    Text(
                        language.text(
                            "The table has no wind speed and direction (ws and wd, or u10 and v10).",
                            "表中没有风速与风向（ws 与 wd，或 u10 与 v10）。")
                    )
                    .foregroundStyle(.secondary)
                }
            }
        }
        .task(id: model.polarValue) { await model.loadWindView() }
    }

    /// Fill one column's missing spans with the Chronos checkpoint, conditioned
    /// on the ticked meteorology, and draw the filled series beside the observed
    /// one. The working table itself is left alone: the result is its own file.
    /// QA/QC: the engine's flags for the target and its meteorology, with a
    /// cleaned copy of the table and the count each check caught.
    private func screening(_ table: TableSummary) -> some View {
        Card(
            language.text("QA/QC screen", "QA/QC 筛查"),
            subtitle: language.text(
                "Flag negatives, implausible maxima, stuck sensors, IQR outliers and out-of-range meteorology; the cleaned copy is written beside the flags.",
                "标记负值、不可能的上限、传感器僵值、IQR 离群与超范围气象；清洗副本与标记表一并写出。")
        ) {
            if model.target.isEmpty {
                Text(language.text("Choose a target on Model.", "请在“模型”页选择目标列。"))
                    .foregroundStyle(.secondary)
            } else {
                FormRow(language.text("Target", "目标")) {
                    ValueRow(
                        label: language.text("Target", "目标"), value: model.target, mono: true)
                }
                FormRow(
                    language.text("Negative values", "负值"),
                    help: language.text(
                        "What the cleaned table does with values below the lower bound (0 unless given).",
                        "清洗表对低于下界（默认 0）的值如何处理。")
                ) {
                    Segments(
                        label: language.text("Negative values", "负值"),
                        selection: $model.screenNegative,
                        options: [
                            ("nan", language.text("NaN", "置空")),
                            ("clip", language.text("Clip", "截断")),
                            ("keep", language.text("Keep", "保留")),
                            ("drop", language.text("Drop", "删除")),
                        ])
                }
                FormRow(
                    language.text("Maximum", "上限"),
                    help: language.text(
                        "Values above this are flagged; 0 leaves the upper bound off.",
                        "高于该值的行会被标记；0 表示不设上限。")
                ) {
                    HStack(spacing: 8) {
                        DecimalField(
                            label: language.text("Maximum", "上限"), value: $model.screenMaxValue)
                        Text(language.text("0 leaves it off", "0 表示关闭"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(
                    language.text("Minimum", "下限"),
                    help: language.text(
                        "A nonzero detection floor; values below it follow the negative-value rule. 0 keeps the engine's lower bound of 0.",
                        "非零检出下限；低于该值的行按负值处理规则处理。0 保持引擎的 0 下界。")
                ) {
                    HStack(spacing: 8) {
                        DecimalField(
                            label: language.text("Minimum", "下限"), value: $model.screenMinValue)
                        Text(language.text("0 keeps the floor at 0", "0 表示下界为 0"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(
                    language.text("Column bounds", "列界限"),
                    help: language.text(
                        "A JSON object of per-column [low, high] plausibility bounds, e.g. {\"ws\": [0, 40]}; empty uses the library's.",
                        "按列的 JSON 合理性界限，例如 {\"ws\": [0, 40]}；留空用库内置值。")
                ) {
                    TextField(
                        "{\"ws\": [0, 40]}", text: $model.screenBounds
                    )
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(maxWidth: 360)
                }
                FormRow(
                    language.text("Stuck sensor", "传感器僵值"),
                    help: language.text(
                        "A constant run at least this long is a stuck sensor; 0 turns the check off.",
                        "至少这么长的恒定段视为传感器僵值；0 关闭该检查。")
                ) {
                    HStack(spacing: 8) {
                        NumberStepper(
                            label: language.text("Stuck sensor", "传感器僵值"),
                            value: $model.screenFlatline, range: 0...200)
                        Text(language.text("rows", "行"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(
                    language.text("IQR fence", "IQR 围栏"),
                    help: language.text(
                        "Tukey fence multiplier; 0 leaves the robust outlier check off.",
                        "Tukey 围栏倍数；0 关闭稳健离群检查。")
                ) {
                    HStack(spacing: 8) {
                        DecimalField(
                            label: language.text("IQR fence", "IQR 围栏"),
                            value: $model.screenIQRRule)
                        Text(language.text("× IQR", "× IQR"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(
                    language.text("Group column", "分组列"),
                    help: language.text(
                        "Order and flatline runs are read within each group, e.g. a station id; empty treats the table as one series.",
                        "组内分别判断顺序与僵值，例如按站点 ID；留空则整表视为一条序列。")
                ) {
                    TextField(
                        language.text("Column, e.g. ID", "列名，如 ID"), text: $model.screenGroup
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 220)
                }
                HStack(spacing: 10) {
                    ToggleChip(
                        text: language.text(
                            "Flag out-of-range meteorology", "标记超范围气象"),
                        on: model.screenMetBounds,
                        help: language.text(
                            "The library's default plausibility bounds for wind, temperature, humidity and pressure.",
                            "库内置的风速、温度、湿度与气压合理性界限。")
                    ) { model.screenMetBounds.toggle() }
                    Spacer(minLength: 0)
                    Button {
                        endEditing()
                        Task { await model.runScreen() }
                    } label: {
                        Label(language.text("Screen", "筛查"), systemImage: "checklist")
                    }
                    .disabled(!model.canScreen)
                }
                if let summary = model.screenSummary {
                    ScreenCountsGrid(summary: summary, language: language)
                    HStack(spacing: 8) {
                        if let path = model.screenPath {
                            PathChip(
                                path: path,
                                revealLabel: language.text("Show in Finder", "在访达中显示"))
                        }
                        Text(
                            language.text(
                                "\(summary.clean.formatted()) of \(summary.rows.formatted()) rows kept",
                                "保留 \(summary.clean.formatted()) / \(summary.rows.formatted()) 行")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    if !model.screenReading.isEmpty {
                        MonoBlock(text: model.screenReading, maxHeight: 180)
                    }
                } else {
                    Text(
                        language.text(
                            "Runs as a job and writes its own files; the working table is left as it is.",
                            "作为任务运行并另写文件；工作表本身保持不变。")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
        }
    }

    /// The target's ACF/PACF and its lead-lag with one driver.
    private func lagStructure(_ table: TableSummary) -> some View {
        Card(
            language.text("Lag structure", "滞后结构"),
            subtitle: language.text(
                "The target's ACF/PACF and, with a driver, the pre-whitened cross-correlation. Suggested lags are candidates, not a model choice.",
                "目标的 ACF/PACF；选定驱动变量时给出预白化互相关。建议滞后只是候选，不是模型选择。")
        ) {
            if model.target.isEmpty {
                Text(language.text("Choose a target on Model.", "请在“模型”页选择目标列。"))
                    .foregroundStyle(.secondary)
            } else {
                let drivers = table.numericFields.map(\.name).filter { $0 != model.target }
                FormRow(
                    language.text("Driver", "驱动变量"),
                    help: language.text(
                        "The CCF asks whether this column leads the target; none gives ACF/PACF only.",
                        "互相关检验该列是否领先目标；选“无”只给 ACF/PACF。")
                ) {
                    Picker(language.text("Driver", "驱动变量"), selection: $model.lagDriver) {
                        Text(language.text("none", "无")).tag("")
                        ForEach(drivers, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 240)
                }
                FormRow(
                    language.text("Maximum lag", "最大滞后"),
                    help: language.text(
                        "Lags (rows) examined either side; the significance band narrows as the record lengthens.",
                        "两侧各检查的滞后行数；记录越长，显著性带越窄。")
                ) {
                    HStack(spacing: 8) {
                        NumberStepper(
                            label: language.text("Maximum lag", "最大滞后"),
                            value: $model.lagMaxLag, range: 1...240)
                        Text(language.text("rows", "行"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(
                    language.text("AR order", "自回归阶数"),
                    help: language.text(
                        "The largest lag the PACF suggests as an autoregressive term.",
                        "PACF 建议作为自回归项的最大滞后。")
                ) {
                    NumberStepper(
                        label: language.text("AR order", "自回归阶数"),
                        value: $model.lagMaxAR, range: 1...96)
                }
                FormRow(
                    language.text("Significance", "显著性水平"),
                    help: language.text(
                        "The white-noise band and the suggested lags use this level.",
                        "白噪声带与建议滞后使用该显著性水平。")
                ) {
                    DecimalField(
                        label: language.text("Significance", "显著性水平"), value: $model.lagAlpha)
                }
                FormRow(
                    language.text("Reindex", "重采样频率"),
                    help: language.text(
                        "A pandas frequency (e.g. h, D) to resample onto before the analysis; empty keeps the record's own index.",
                        "分析前重采样用的 pandas 频率（如 h、D）；留空保持原索引。")
                ) {
                    TextField("h", text: $model.lagFreq)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 120)
                }
                HStack(spacing: 10) {
                    ToggleChip(
                        text: language.text("Pre-whiten the CCF", "预白化互相关"),
                        on: model.lagPrewhiten,
                        help: language.text(
                            "Box–Jenkins pre-whitening keeps shared seasonality from producing spurious peaks.",
                            "Box–Jenkins 预白化避免共同季节性造成虚假峰值。")
                    ) { model.lagPrewhiten.toggle() }
                    Spacer(minLength: 0)
                    Button {
                        endEditing()
                        Task { await model.runLag() }
                    } label: {
                        Label(language.text("Diagnose", "诊断"), systemImage: "waveform.path")
                    }
                    .disabled(!model.canLag)
                }
                if let summary = model.lagSummary {
                    Text(
                        language.text(
                            "\(summary.n.formatted()) observations · white-noise band ±\(String(format: "%.3f", summary.band))",
                            "\(summary.n.formatted()) 个观测 · 白噪声带 ±\(String(format: "%.3f", summary.band))")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    LagCurveChart(
                        title: language.text("Autocorrelation (ACF)", "自相关（ACF）"),
                        points: model.lagACF)
                    LagCurveChart(
                        title: language.text(
                            "Partial autocorrelation (PACF)", "偏自相关（PACF）"),
                        points: model.lagPACF)
                    if !model.lagCCF.isEmpty {
                        LagCurveChart(
                            title: language.text(
                                "Cross-correlation (CCF; a driver lead is a positive lag)",
                                "互相关（CCF；驱动领先为正滞后）"),
                            points: model.lagCCF, band: summary.band)
                    }
                    let ar = summary.targetARLags.map(String.init).joined(separator: ", ")
                    if !ar.isEmpty {
                        Text(
                            language.text(
                                "Suggested AR lags: \(ar)", "建议自回归滞后：\(ar)")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    if let driver = summary.driver, let peak = summary.peakLag {
                        Text(
                            language.text(
                                "\(driver) leads \(summary.target) most strongly at lag \(peak).",
                                "\(driver) 在滞后 \(peak) 处对 \(summary.target) 的领先最强。")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                } else {
                    Text(
                        language.text(
                            "Runs as a job and writes the curves; the working table is left as it is.",
                            "作为任务运行并写出曲线；工作表本身保持不变。")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
        }
    }

    private func imputation(_ table: TableSummary) -> some View {
        Card(
            language.text("Gap imputation", "缺失填补"),
            subtitle: language.text(
                "Chronos fills one column's missing spans from the observed context either side, conditioned on the meteorology.",
                "Chronos 利用缺口两侧的观测上下文、以气象为条件，填补某一列的缺失时段。")
        ) {
            let choices = table.numericFields.map(\.name)
            if choices.isEmpty {
                Text(language.text("No numeric column to fill.", "没有可填补的数值列。"))
                    .foregroundStyle(.secondary)
            } else {
                FormRow(language.text("Column", "列")) {
                    Picker(language.text("Column", "列"), selection: $model.imputeColumn) {
                        ForEach(choices, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 240)
                }
                if let field = table.numericFields.first(where: { $0.name == model.imputeColumn }) {
                    Text(
                        language.text(
                            "\(field.missing.formatted()) missing rows in this column.",
                            "该列有 \(field.missing.formatted()) 行缺失。")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
                FormRow(
                    language.text("Direction", "方向"),
                    help: language.text(
                        "Roll across each gap from the observed context before it, after it, or both, blending by proximity to each edge.",
                        "从缺口前、缺口后或两侧的观测上下文滚动预测，双向时按到两端的距离融合。")
                ) {
                    Segments(
                        label: language.text("Direction", "方向"),
                        selection: $model.imputeDirection,
                        options: [
                            ("bidirectional", language.text("Both", "双向")),
                            ("forward", language.text("Forward", "向前")),
                            ("backward", language.text("Backward", "向后")),
                        ])
                }
                FormRow(
                    language.text("Maximum gap", "最大缺口"),
                    help: language.text(
                        "Only spans no longer than this many steps are filled; 0 fills every gap.",
                        "只填补不超过该步数的缺口；0 表示填补所有缺口。")
                ) {
                    HStack(spacing: 8) {
                        NumberStepper(
                            label: language.text("Maximum gap", "最大缺口"),
                            value: $model.imputeMaxGap, range: 0...8760, step: 1)
                        Text(language.text("rows", "行"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(
                    language.text("Interval levels", "区间水平"),
                    help: language.text(
                        "Comma-separated lower, median and upper quantiles; empty keeps 0.1,0.5,0.9.",
                        "逗号分隔的下、中、上分位数；留空用 0.1、0.5、0.9。")
                ) {
                    TextField("0.1,0.5,0.9", text: $model.imputeQuantiles)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 180)
                }
                HStack(spacing: 10) {
                    ToggleChip(
                        text: language.text(
                            "Condition on the ticked meteorology", "以勾选的气象为条件"),
                        on: model.imputeUseMet
                    ) { model.imputeUseMet.toggle() }
                    ToggleChip(
                        text: language.text("Calibrate the intervals", "校准区间"),
                        on: model.imputeCalibrate,
                        help: language.text(
                            "Split-conformal calibration of the emitted interval before it is written.",
                            "写出前对区间做分割共形校准。")
                    ) { model.imputeCalibrate.toggle() }
                    Spacer(minLength: 0)
                    Button {
                        endEditing()
                        Task { await model.runImpute() }
                    } label: {
                        Label(language.text("Impute", "填补"), systemImage: "bandage")
                    }
                    .disabled(!model.canImpute)
                }
                if let series = model.imputeSeries {
                    let names = ["observed", "lower", "upper", "imputed"]
                        .filter { series.columns[$0] != nil }
                    SeriesChart(
                        payload: series, names: names, language: language,
                        context: ["observed", "lower", "upper"])
                    HStack(spacing: 8) {
                        PathChip(
                            path: series.path,
                            revealLabel: language.text("Show in Finder", "在访达中显示"))
                        Text(
                            language.text(
                                "\(model.imputeFilled.formatted()) rows filled",
                                "已填补 \(model.imputeFilled.formatted()) 行")
                        )
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                } else {
                    Text(
                        language.text(
                            "Runs as a job and writes its own file; the working table is left as it is.",
                            "作为任务运行并另写文件；工作表本身保持不变。")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
        }
    }

    /// Every column's spread over the rows kept, as the Qt Data tab's table.
    private var statistics: some View {
        Card(
            language.text("Statistics", "统计"),
            subtitle: model.statsRows > 0
                ? language.text(
                    "Every column over the \(model.statsRows.formatted()) rows kept.",
                    "保留的 \(model.statsRows.formatted()) 行上各列的统计。")
                : language.text(
                    "Every column's count, missing share and spread.",
                    "各列的计数、缺失比例与分布。")
        ) {
            if model.columnStats.isEmpty {
                Text(language.text("Reading the table…", "正在读取表格…"))
                    .foregroundStyle(.secondary)
            } else {
                StatsGrid(rows: model.columnStats, language: language)
            }
        }
        .task(id: model.tableRevision) { await model.loadStats() }
    }
}

/// How many rows each QA/QC check flagged, in the fixed order of the flags.
struct ScreenCountsGrid: View {
    let summary: ScreenSummary
    let language: Language

    private var rows: [(String, String, Int)] {
        [
            (
                "flag_negative", language.text("Below range", "低于范围"),
                summary.count("flag_negative")
            ),
            (
                "flag_above_max", language.text("Above range", "高于范围"),
                summary.count("flag_above_max")
            ),
            (
                "flag_flatline", language.text("Stuck sensor", "传感器僵值"),
                summary.count("flag_flatline")
            ),
            (
                "flag_iqr_outlier", language.text("IQR outliers", "IQR 离群"),
                summary.count("flag_iqr_outlier")
            ),
            (
                "flag_met_bounds", language.text("Meteorology", "气象越界"),
                summary.count("flag_met_bounds")
            ),
            (
                "flag_any", language.text("Any check", "任一检查"),
                summary.count("flag_any")
            ),
        ]
    }

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 24, verticalSpacing: 6) {
            ForEach(rows, id: \.0) { row in
                GridRow {
                    Text(row.1)
                    Text(row.2.formatted())
                        .monospacedDigit()
                        .gridColumnAlignment(.trailing)
                }
            }
        }
        .font(.callout)
    }
}

/// One lag curve: a bar at each lag, with the white-noise band drawn when the
/// curve has one (the CCF; the ACF/PACF use the target's own band in the text).
struct LagCurveChart: View {
    let title: String
    let points: [LagPoint]
    var band: Double?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.callout.weight(.semibold))
                .foregroundStyle(.secondary)
            Chart {
                if let band {
                    RuleMark(y: .value("band", band))
                        .foregroundStyle(Theme.baseline)
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                    RuleMark(y: .value("band", -band))
                        .foregroundStyle(Theme.baseline)
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                }
                ForEach(points) { point in
                    BarMark(
                        x: .value("lag", point.lag),
                        y: .value("value", point.value)
                    )
                    .foregroundStyle(Theme.series1)
                }
            }
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: 6)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                        .foregroundStyle(Theme.gridline)
                    AxisValueLabel()
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(Theme.mutedText)
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                        .foregroundStyle(Theme.gridline)
                    AxisValueLabel()
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(Theme.mutedText)
                }
            }
            .frame(minHeight: 150)
            .accessibilityLabel(title)
        }
    }
}

/// One cycle's mean lines over the engine's bins, with their confidence bands.
/// (`CycleChart` is the decomposition's per-component cycle in ComponentCharts.)
struct ProfileChart: View {
    let profile: CycleProfile

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(profile.label)
                .font(.callout.weight(.semibold))
                .foregroundStyle(.secondary)
            Chart {
                ForEach(profile.series) { series in
                    ForEach(Array(profile.x.enumerated()), id: \.offset) { index, bin in
                        if let low = at(series.low, index), let high = at(series.high, index) {
                            AreaMark(
                                x: .value("Bin", bin),
                                yStart: .value("Low", low),
                                yEnd: .value("High", high)
                            )
                            .foregroundStyle(by: .value("Series", series.name))
                            .opacity(0.18)
                        }
                        if let mean = at(series.mean, index) {
                            LineMark(
                                x: .value("Bin", bin),
                                y: .value("Mean", mean)
                            )
                            .foregroundStyle(by: .value("Series", series.name))
                            .symbol(.circle)
                        }
                    }
                }
            }
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: min(profile.x.count, 8)))
            }
            .chartLegend(position: .top, alignment: .leading)
            .frame(height: 140)
        }
    }

    private func at(_ values: [Double?], _ index: Int) -> Double? {
        values.indices.contains(index) ? values[index] : nil
    }
}

/// Every column's spread, as the Qt Data tab's Statistics table draws it.
struct StatsGrid: View {
    let rows: [ColumnStats]
    let language: Language

    var body: some View {
        ScrollView(.horizontal) {
            Grid(alignment: .trailing, horizontalSpacing: 16, verticalSpacing: 5) {
                GridRow {
                    Text(language.text("Column", "列")).gridColumnAlignment(.leading)
                    Text(language.text("Values", "有效值"))
                    Text(language.text("Missing", "缺失"))
                    Text(language.text("Mean", "均值"))
                    Text("SD")
                    Text(language.text("Min", "最小"))
                    Text("25 %")
                    Text(language.text("Median", "中位数"))
                    Text("75 %")
                    Text(language.text("Max", "最大"))
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(Theme.mutedText)
                Divider()
                ForEach(rows) { row in
                    GridRow {
                        Text(row.name)
                            .font(.callout.monospaced())
                            .gridColumnAlignment(.leading)
                        Text(row.values.formatted()).font(.callout.monospacedDigit())
                        Text(String(format: "%.1f %%", row.missingPct))
                            .font(.callout.monospacedDigit())
                        number(row.mean)
                        number(row.sd)
                        number(row.minimum)
                        number(row.q25)
                        number(row.median)
                        number(row.q75)
                        number(row.maximum)
                    }
                }
            }
            .padding(12)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .well()
    }

    private func number(_ value: Double?) -> some View {
        Text(value.map { String(format: "%.4g", $0) } ?? "—")
            .font(.callout.monospacedDigit())
    }
}

/// A column's role as a small coloured dot and a word.
struct RoleLabel: View {
    let role: String
    let language: Language

    var body: some View {
        let (word, color): (String, Color) =
            switch role {
            case "target": (language.text("target", "目标"), Theme.accent)
            case "met": (language.text("met", "气象"), Theme.series3)
            case "time": (language.text("time", "时间"), Theme.series2)
            default: (language.text("other", "其他"), Theme.context)
            }
        HStack(spacing: 6) {
            Circle().fill(color).frame(width: 7, height: 7)
            Text(word)
        }
        .accessibilityElement(children: .combine)
    }
}

/// Missing values as a count and, when there are any, their share.
struct MissingLabel: View {
    let missing: Int
    let rows: Int

    var body: some View {
        if missing == 0 {
            Text("0").foregroundStyle(.secondary).monospacedDigit()
        } else {
            let share = rows > 0 ? 100 * Double(missing) / Double(rows) : 0
            HStack(spacing: 4) {
                if share >= 20 {
                    Image(systemName: Tone.warning.symbol).foregroundStyle(Theme.warning)
                }
                Text("\(missing.formatted()) (\(String(format: "%.1f", share)) %)")
                    .monospacedDigit()
            }
        }
    }
}

/// The first rows as the engine read them, scrolling sideways when there are many
/// columns. A column header sorts by its column -- numbers by value, text the
/// Finder's way, blanks after everything in either direction -- and a second
/// click reverses it; the context menu copies the rows as TSV, header first.
struct PreviewGrid: View {
    let columns: [String]
    let rows: [[String: JSONValue]]
    let language: Language
    @State private var sort: Sort?

    private struct Sort: Equatable {
        var column: String
        var ascending: Bool
    }

    private var orderedRows: [[String: JSONValue]] {
        guard let sort else { return rows }
        return Self.ordered(rows, column: sort.column, ascending: sort.ascending)
    }

    /// The rows ordered by one column. A blank is after every value whichever
    /// way the sort runs, as Finder keeps an empty cell at the end.
    static func ordered(
        _ rows: [[String: JSONValue]], column: String, ascending: Bool
    ) -> [[String: JSONValue]] {
        rows.sorted { a, b in
            let av = a[column], bv = b[column]
            let aMissing = missing(av), bMissing = missing(bv)
            if aMissing != bMissing { return bMissing }
            if aMissing { return false }
            let order = compareValues(av, bv)
            return ascending ? order < 0 : order > 0
        }
    }

    private static func missing(_ value: JSONValue?) -> Bool {
        switch value {
        case .none, .some(.null): return true
        default: return false
        }
    }

    private static func number(_ value: JSONValue?) -> Double? {
        switch value {
        case let .some(.int(number)): return Double(number)
        case let .some(.double(number)): return number
        default: return nil
        }
    }

    private static func compareValues(_ a: JSONValue?, _ b: JSONValue?) -> Int {
        if let x = number(a), let y = number(b) {
            return x < y ? -1 : (x > y ? 1 : 0)
        }
        let result = CellText.format(a).localizedStandardCompare(CellText.format(b))
        return result == .orderedAscending ? -1 : (result == .orderedDescending ? 1 : 0)
    }

    var body: some View {
        ScrollView(.horizontal) {
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 5) {
                GridRow {
                    ForEach(columns, id: \.self) { name in
                        Button {
                            toggleSort(name)
                        } label: {
                            HStack(spacing: 3) {
                                Text(name)
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(Theme.mutedText)
                                if sort?.column == name {
                                    Image(
                                        systemName: sort?.ascending == true
                                            ? "chevron.up" : "chevron.down"
                                    )
                                    .font(.caption2)
                                    .foregroundStyle(Theme.accent)
                                }
                            }
                        }
                        .buttonStyle(.plain)
                        .help(language.text("Sort by this column", "按此列排序"))
                        .gridColumnAlignment(.trailing)
                    }
                }
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(Array(orderedRows.enumerated()), id: \.offset) { _, row in
                    GridRow {
                        ForEach(columns, id: \.self) { name in
                            Text(CellText.format(row[name]))
                                .font(.callout.monospacedDigit())
                                .lineLimit(1)
                        }
                    }
                }
            }
            .textSelection(.enabled)
            .padding(12)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .well()
        .contextMenu {
            Button(language.text("Copy rows", "复制行")) {
                copyRows()
            }
        }
    }

    private func toggleSort(_ column: String) {
        if let sort, sort.column == column {
            self.sort = Sort(column: column, ascending: !sort.ascending)
        } else {
            sort = Sort(column: column, ascending: true)
        }
    }

    private func copyRows() {
        var lines = [columns.joined(separator: "\t")]
        for row in orderedRows {
            lines.append(columns.map { CellText.format(row[$0]) }.joined(separator: "\t"))
        }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(lines.joined(separator: "\n"), forType: .string)
    }
}

/// One cell of an engine table as text.
enum CellText {
    static func format(_ value: JSONValue?) -> String {
        switch value {
        case .none, .some(.null), .some(.array), .some(.object):
            return "—"
        case let .some(.string(text)):
            return text
        case let .some(.bool(flag)):
            return flag ? "true" : "false"
        case let .some(.int(number)):
            return String(number)
        case let .some(.double(number)):
            if number.rounded() == number, abs(number) < 1e12 {
                return String(Int(number))
            }
            return String(format: "%.4g", number)
        }
    }
}

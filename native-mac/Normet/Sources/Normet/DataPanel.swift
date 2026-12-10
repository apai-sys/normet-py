import Charts
import SwiftUI

/// Working table inspection: overview, time series, met features, EIV/BLH tools, exclusions, cycles, wind, stats, QA/QC, lag, imputation.
struct DataPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }

    var body: some View {
        if let table = model.table {
            WorkbenchSplit(model: model) {
                railHeader(table)
                workingTable(table)
            } results: {
                summaryTiles(table)
                SubTabBar(items: dataSubTabs(table), selection: $model.dataSubTab)
                switch model.dataSubTab {
                case "cycles":
                    cycles(table)
                case "wind":
                    wind(table)
                case "columns":
                    columns(table)
                    statistics
                case "tools":
                    screening(table)
                    lagStructure(table)
                    imputation(table)
                default:
                    record(table)
                    if !table.preview.isEmpty {
                        Card(L.text("First rows", "前几行"),
                             subtitle: L.text("\(table.preview.count) of \(table.rows.formatted())", "共 \(table.rows.formatted()) 行，显示前 \(table.preview.count) 行")) {
                            PreviewGrid(columns: table.columns, rows: table.preview, language: L)
                        }
                    }
                    ReadingCard(title: L.text("The engine's reading", "引擎的解读"), text: model.tableReading, language: L)
                }
            }
        } else {
            Page {
                bar
                EmptyCard(L.text("No table yet", "还没有表格"), symbol: "tablecells",
                          message: L.text("Open a CSV, Excel or Parquet table, or pick one of the bundled examples — MY1 is a London kerbside record with its meteorology.",
                                          "打开 CSV、Excel 或 Parquet 表格，或选择内置示例——MY1 是带气象的伦敦路边站记录。")) {
                    HStack(spacing: 10) {
                        openButton.prominent().controlSize(.large)
                        if let first = model.examples.first {
                            Button(L.text("Load \(first.title)", "载入 \(first.title)")) { Task { await model.load(example: first.key) } }.controlSize(.large)
                        }
                    }
                }
            }
        }
    }

    private func dataSubTabs(_ table: TableSummary) -> [SubTabBar.Item] {
        [
            .init(id: "overview", title: L.text("Overview", "概览"), symbol: "chart.xyaxis.line"),
            .init(id: "cycles", title: L.text("Cycles", "周期"), symbol: "clock"),
            .init(id: "wind", title: L.text("Wind", "风况"), symbol: "wind"),
            .init(id: "columns", title: L.text("Columns", "列与统计"), symbol: "tablecells", badge: "\(table.columns.count)"),
            .init(id: "tools", title: L.text("Tools", "清洗·滞后"), symbol: "checklist",
                  dot: (model.screenSummary != nil || model.lagSummary != nil || model.imputeSeries != nil) ? Theme.good : nil),
        ]
    }

    private func railHeader(_ table: TableSummary) -> some View {
        Card(L.text("Data source", "数据源")) {
            Flow(spacing: 6) {
                openButton.controlSize(.small)
                Menu {
                    ForEach(model.examples) { ex in Button(ex.title) { Task { await model.load(example: ex.key) } } }
                } label: { Label(L.text("Examples", "示例"), systemImage: "sparkles.rectangle.stack") }
                    .fixedSize().controlSize(.small).disabled(model.examples.isEmpty)
            }
            if let path = model.tablePath { PathChip(path: path, revealLabel: L.text("Show in Finder", "在访达中显示")) }
            Rule()
            ColumnMenuRow(label: L.text("Timestamp column", "时间戳列"),
                          help: L.text("Automatic takes date, datetime, timestamp or time, in that order.",
                                       "自动按 date、datetime、timestamp、time 顺序取用。"),
                          selection: $model.dateColumn, columns: table.columns, noneTitle: L.text("Automatic", "自动"))
        }
    }

    private func summaryTiles(_ table: TableSummary) -> some View {
        TileGrid(minimum: 118, spacing: 8) {
            StatTile(label: L.text("Rows", "行数"), value: table.rows.formatted())
            StatTile(label: L.text("Columns", "列数"), value: "\(table.columns.count)")
            StatTile(label: L.text("From", "起"), value: table.start.map { String($0.prefix(10)) } ?? "—", detail: table.start.map { String($0.dropFirst(11)) } ?? "")
            StatTile(label: L.text("To", "止"), value: table.end.map { String($0.prefix(10)) } ?? "—", detail: table.end.map { String($0.dropFirst(11)) } ?? "")
            StatTile(label: L.text("Targets", "目标列"), value: "\(table.targetFields.count)", detail: table.targetFields.map(\.name).joined(separator: ", "))
            StatTile(label: L.text("Meteorology", "气象列"), value: "\(table.metFields.count)", detail: table.metFields.map(\.name).joined(separator: ", "))
        }
    }

    private var openButton: some View {
        Button { NormetFileActions.openDialog(model) } label: { Label(L.text("Open a table…", "打开表格…"), systemImage: "folder") }
    }

    private var bar: some View {
        PanelBar {
            openButton
            Menu {
                ForEach(model.examples) { ex in Button(ex.title) { Task { await model.load(example: ex.key) } } }
            } label: { Label(L.text("Examples", "示例"), systemImage: "sparkles.rectangle.stack") }
                .fixedSize().disabled(model.examples.isEmpty)
            Spacer(minLength: 0)
            if let path = model.tablePath { PathChip(path: path, revealLabel: L.text("Show in Finder", "在访达中显示")) }
        }
    }

    private func record(_ table: TableSummary) -> some View {
        let choices = table.numericFields.map(\.name)
        return Card(L.text("The record", "序列"),
                    subtitle: L.text("The chosen variable over the whole table, reduced to what the chart can show.", "所选变量在整张表上的时间序列，按绘图预算压缩。")) {
            if choices.isEmpty {
                Text(L.text("No numeric column to draw.", "没有可绘制的数值列。")).foregroundStyle(.secondary)
            } else if let s = model.recordSeries, s.columns[model.cycleColumn] != nil {
                SeriesChart(payload: s, names: [model.cycleColumn], language: L,
                            onPrintFigure: { model.openPrintFigure(kind: "series") })
                Caption(L.text("\(s.shown.formatted()) of \(s.rows.formatted()) rows drawn", "绘制 \(s.shown.formatted()) / \(s.rows.formatted()) 行"))
            } else {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(L.text("Loading series…", "正在读取时间序列…")).font(.callout).foregroundStyle(.secondary)
                }.padding(.vertical, 12)
            }
        } accessory: {
            if !choices.isEmpty {
                Picker(L.text("Time series of", "时间序列变量"), selection: $model.cycleColumn) {
                    ForEach(choices, id: \.self) { Text($0).tag($0) }
                }
                .pickerStyle(.menu).labelsHidden().controlSize(.small).fixedSize()
            }
        }
        .task(id: "\(model.tablePath ?? "")|\(model.cycleColumn)") { await model.loadRecord() }
    }

    private func workingTable(_ table: TableSummary) -> some View {
        Card(L.text("Working table", "工作表"),
             subtitle: L.text("Attach meteorology, physics features, EIV/BLH correction, and excluded spans.",
                              "附加气象、物理特征、EIV/BLH 校准与排除时段。")) {
            Flow(spacing: 6) {
                Button { NormetFileActions.attachMetDialog(model) } label: {
                    Label(L.text("Attach met…", "附加气象…"), systemImage: "link.badge.plus")
                }.controlSize(.small).disabled(model.sourcePath == nil || model.busy)
                Menu {
                    Button(L.text("Physics features", "物理特征")) { Task { await model.runMetFeatures(includeMemory: false, includeStability: false) } }
                    Button(L.text("Physics and memory features", "物理与记忆特征")) { Task { await model.runMetFeatures(includeMemory: true, includeStability: false) } }
                    Divider()
                    Button(L.text("Physics + nocturnal stability & HDD proxies", "物理特征 + 夜间稳定度与供暖代理（HDD）")) {
                        Task { await model.runMetFeatures(includeMemory: false, includeStability: true) }
                    }
                    Button(L.text("Physics + memory + stability & HDD proxies", "全量：物理 + 记忆 + 稳定度与供暖代理")) {
                        Task { await model.runMetFeatures(includeMemory: true, includeStability: true) }
                    }
                } label: { Label(L.text("Add met features", "添加气象特征"), systemImage: "function") }
                    .fixedSize().controlSize(.small).disabled(model.sourcePath == nil || model.busy)
                Button {
                    if let p = chooseFile([.commaSeparatedText, .data]) { Task { await model.joinTrajectoryFeatures(path: p) } }
                } label: {
                    Label(L.text("Join trajectory…", "并入轨迹…"), systemImage: "point.topleft.down.curvedto.point.bottomright.up")
                }.controlSize(.small).disabled(model.sourcePath == nil || model.busy)
            }
            if let a = model.metAttachment {
                Text(L.text("\(a.fileName): \(a.matched.formatted())/\(a.rows.formatted()) matched (\(String(format: "%.0f", a.coverage * 100)) %)",
                            "\(a.fileName)：匹配 \(a.matched.formatted())/\(a.rows.formatted()) (\(String(format: "%.0f", a.coverage * 100)) %)")).font(.caption).foregroundStyle(.secondary)
            }
            if let j = model.trajectoryJoin {
                Text(L.text("\(j.fileName): \(j.added.count) col(s) joined (\(String(format: "%.0f", j.coverage * 100)) %)",
                            "\(j.fileName)：并入 \(j.added.count) 列 (\(String(format: "%.0f", j.coverage * 100)) %)")).font(.caption).foregroundStyle(.secondary)
            }
            Flow(spacing: 8) {
                TextField(L.text("Group column", "分组列"), text: $model.metFeatureGroup)
                    .textFieldStyle(.roundedBorder).font(.caption.monospaced()).frame(width: 112)
                HStack(spacing: 4) {
                    Caption(L.text("τ", "滞留"))
                    DecimalField(label: L.text("Residence time, hours", "滞留时间（小时）"), value: $model.metFeatureTau)
                    Caption("h")
                }
                Segments(label: L.text("Temperature unit", "温度单位"), selection: $model.metFeatureTempUnit,
                         options: [("auto", L.text("auto", "自动")), ("C", "°C"), ("K", "K")])
            }
            if let f = model.featureAddition, !f.added.isEmpty {
                Text(L.text("Features added: \(f.added.joined(separator: ", "))", "已添加特征：\(f.added.joined(separator: "、"))"))
                    .font(.caption).foregroundStyle(.secondary)
            }
            if model.numericColumns.count >= 2 {
                VStack(spacing: 8) {
                    DisclosureGroup(L.text("Calibrate met errors (EIV)", "校准气象测量误差（EIV）")) {
                        VStack(alignment: .leading, spacing: 8) {
                            Flow(spacing: 6) {
                                InlineColumnPicker(label: L.text("Noisy", "含噪列"), selection: $model.calMetColumn, columns: model.numericColumns)
                                InlineColumnPicker(label: L.text("Ref", "真值列"), selection: $model.calRefColumn, columns: model.numericColumns)
                                ToggleChip(text: L.text("Log-positive", "对数正值"), on: model.calLogPositive) { model.calLogPositive.toggle() }
                                ToggleChip(text: L.text("Replace", "原地替换"), on: model.calReplace) { model.calReplace.toggle() }
                            }
                            Button(L.text("Calibrate", "运行校准")) { Task { await model.runCalibrateMet() } }
                                .controlSize(.small).disabled(model.calibrateMetParams() == nil || model.busy)
                            if !model.calSummaryText.isEmpty { MonoBlock(text: model.calSummaryText) }
                        }.padding(.top, 8)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 7).well()
                    DisclosureGroup(L.text("Fuse latent BLH (RTS Kalman)", "零探空潜变量 BLH 融合")) {
                        VStack(alignment: .leading, spacing: 8) {
                            Flow(spacing: 6) {
                                InlineColumnPicker(label: L.text("BLH", "BLH 列"), selection: $model.fuseBlhColumn, columns: model.numericColumns)
                                InlineColumnPicker(label: L.text("WS", "风速"), selection: $model.fuseWsColumn, columns: model.numericColumns)
                                InlineColumnPicker(label: L.text("Temp", "温度"), selection: $model.fuseTempColumn, columns: model.numericColumns)
                                HStack(spacing: 4) {
                                    Caption("τ")
                                    DecimalField(label: L.text("Kalman tau, hours", "卡尔曼时标（小时）"), value: $model.fuseKalmanTau)
                                    Caption("h")
                                }
                                ToggleChip(text: L.text("Replace", "原地替换"), on: model.fuseReplace) { model.fuseReplace.toggle() }
                            }
                            Button(L.text("Fuse BLH", "运行融合")) { Task { await model.runFuseBlh() } }
                                .controlSize(.small).disabled(model.fuseBlhParams() == nil || model.busy)
                            if !model.fuseSummaryText.isEmpty { MonoBlock(text: model.fuseSummaryText) }
                        }.padding(.top, 8)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 7).well()
                }.padding(.top, 2)
            }
            Rule()
            VStack(alignment: .leading, spacing: 8) {
                Text(L.text("Leave spans out", "排除时段")).fontWeight(.medium)
                WellEditor(text: $model.exclusionText, placeholder: "2024-01-01 .. 2024-01-31\n2024-06-01", height: 74)
                Caption(L.text("One span per line, a .. b. A date alone means its whole day; blank lines and # comments are ignored. Applying writes a copy of the table without those rows, and every later step reads the copy.",
                               "每行一个时段，写作 a .. b；只写日期表示整天；空行和 # 注释忽略。应用后会写出一份去掉这些行的表格副本，之后所有步骤都读取该副本。"), muted: true)
                let noSpans = model.exclusionLinesAreEmpty && model.exclusionSpans.isEmpty
                HStack(spacing: 8) {
                    Button(L.text("Apply", "应用")) { Task { await model.applyExclusions() } }.disabled(model.busy || noSpans)
                    Button(L.text("Clear", "清除")) { Task { await model.clearExclusions() } }.disabled(model.busy || noSpans)
                    Spacer(minLength: 0)
                    Text(leftOutText).font(.callout.monospacedDigit()).foregroundStyle(model.rowsLeftOut > 0 ? Theme.warning : .secondary)
                }
                if !model.exclusionSpans.isEmpty {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 200), alignment: .leading)], alignment: .leading, spacing: 6) {
                        ForEach(model.exclusionSpans) { Chip(text: $0.text, symbol: "calendar.badge.minus") }
                    }
                }
            }
        }
    }

    private var leftOutText: String {
        if model.rowsLeftOut > 0 { return L.text("\(model.rowsLeftOut.formatted()) rows left out", "已排除 \(model.rowsLeftOut.formatted()) 行") }
        return model.exclusionSpans.isEmpty ? "" : L.text("No row falls in the spans", "时段内没有数据行")
    }

    private func columns(_ table: TableSummary) -> some View {
        Card(L.text("Columns", "列"),
             subtitle: L.text("The roles are the engine's; Model decides what is fitted.", "角色由引擎判定；实际参与拟合的列在“模型”页选择。")) {
            Table(table.fields) {
                TableColumn(L.text("Column", "列")) { Text($0.name).font(.body.monospaced()) }
                TableColumn(L.text("Role", "角色")) { RoleLabel(role: $0.role, language: L) }
                TableColumn(L.text("Missing", "缺失")) { MissingLabel(missing: $0.missing, rows: table.rows) }
                TableColumn(L.text("Range", "范围")) { f in
                    Text(f.minimum.flatMap { lo in f.maximum.map { String(format: "%.3g … %.3g", lo, $0) } } ?? "—")
                        .monospacedDigit().foregroundStyle(.secondary)
                }
            }
            .frame(height: min(CGFloat(table.fields.count), 14) * 24 + 32)
            .clipShape(RoundedRectangle(cornerRadius: Theme.controlRadius))
            .overlay { RoundedRectangle(cornerRadius: Theme.controlRadius).strokeBorder(Theme.hairline) }
        }
    }

    private func cycles(_ table: TableSummary) -> some View {
        Card(L.text("Cycles", "周期"),
             subtitle: L.text("The mean by hour of day, day of week and month, with its 95 % confidence band.", "按一天中的小时、星期与月份求平均，附 95 % 置信带。")) {
            let choices = table.numericFields.map(\.name)
            if choices.isEmpty {
                Text(L.text("No numeric column to average.", "没有可平均的数值列。")).foregroundStyle(.secondary)
            } else {
                ColumnMenuRow(label: L.text("Cycles of", "周期变量"), selection: $model.cycleColumn, columns: choices)
                if model.cycleProfiles.isEmpty {
                    Text(L.text("The record's time step shows no cycle.", "该记录的时间步长看不出周期。")).foregroundStyle(.secondary)
                } else {
                    ForEach(model.cycleProfiles) { ProfileChart(profile: $0) }
                }
            }
        } accessory: {
            PrintFigureButton(model: model, kind: "cycles")
        }
        .task(id: model.cycleColumn) { await model.loadCycles() }
    }

    private func wind(_ table: TableSummary) -> some View {
        Card(L.text("Wind", "风况"),
             subtitle: L.text("How often the wind blows from each direction by speed, the same cut by the chosen value's concentration, and its mean by direction and speed.",
                              "按风速分层的风向频率、按所选数值浓度分层的风向频率，以及按风向与风速分组的均值。")) {
            let choices = table.numericFields.map(\.name)
            if choices.isEmpty {
                Text(L.text("No numeric column to plot.", "没有可绘制的数值列。")).foregroundStyle(.secondary)
            } else {
                ColumnMenuRow(label: L.text("Variable", "数值"), selection: $model.polarValue, columns: choices)
                if let view = model.windView, view.hasWind {
                    if let s = view.speed { RoseChart(rose: s, language: L, title: L.text("Wind rose", "风玫瑰"), unit: "m/s") }
                    if let p = view.pollution { RoseChart(rose: p, language: L, title: L.text("Pollution rose", "污染玫瑰"), unit: model.polarValue) }
                    if let pol = view.polar { WindRose(payload: pol, language: L, unit: model.polarValue) }
                    if view.derived { Caption(L.text("Wind speed and direction made from u10 and v10.", "风速与风向由 u10 与 v10 推得。")) }
                } else if model.windView != nil {
                    Text(L.text("The table has no wind speed and direction (ws and wd, or u10 and v10).", "表中没有风速与风向（ws 与 wd，或 u10 与 v10）。")).foregroundStyle(.secondary)
                }
            }
        } accessory: {
            if model.windView?.hasWind == true {
                HStack(spacing: 6) {
                    PrintFigureButton(model: model, kind: "roses")
                    PrintFigureButton(model: model, kind: "polar")
                }
            }
        }
        .task(id: model.polarValue) { await model.loadWindView() }
    }

    private func screening(_ table: TableSummary) -> some View {
        Card(L.text("QA/QC screen", "QA/QC 筛查"),
             subtitle: L.text("Flag negatives, implausible maxima, stuck sensors, IQR outliers and out-of-range meteorology; the cleaned copy is written beside the flags.",
                              "标记负值、不可能的上限、传感器僵值、IQR 离群与超范围气象；清洗副本与标记表一并写出。")) {
            if model.target.isEmpty {
                Text(L.text("Choose a target on Model.", "请在“模型”页选择目标列。")).foregroundStyle(.secondary)
            } else {
                FormRow(L.text("Target", "目标")) { ValueRow(label: L.text("Target", "目标"), value: model.target, mono: true) }
                SegmentRow(label: L.text("Negative values", "负值"),
                           help: L.text("What the cleaned table does with values below the lower bound (0 unless given).", "清洗表对低于下界（默认 0）的值如何处理。"),
                           selection: $model.screenNegative,
                           options: [("nan", L.text("NaN", "置空")), ("clip", L.text("Clip", "截断")), ("keep", L.text("Keep", "保留")), ("drop", L.text("Drop", "删除"))])
                DecimalRow(label: L.text("Maximum", "上限"), value: $model.screenMaxValue, unit: L.text("0 leaves it off", "0 表示关闭"),
                           help: L.text("Values above this are flagged; 0 leaves the upper bound off.", "高于该值的行会被标记；0 表示不设上限。"))
                DecimalRow(label: L.text("Minimum", "下限"), value: $model.screenMinValue, unit: L.text("0 keeps the floor at 0", "0 表示下界为 0"),
                           help: L.text("A nonzero detection floor; values below it follow the negative-value rule. 0 keeps the engine's lower bound of 0.", "非零检出下限；低于该值的行按负值处理规则处理。0 保持引擎的 0 下界。"))
                TextRow(label: L.text("Column bounds", "列界限"), placeholder: "{\"ws\": [0, 40]}", text: $model.screenBounds,
                        help: L.text("A JSON object of per-column [low, high] plausibility bounds, e.g. {\"ws\": [0, 40]}; empty uses the library's.", "按列的 JSON 合理性界限，例如 {\"ws\": [0, 40]}；留空用库内置值。"), mono: true, width: 360)
                StepperRow(label: L.text("Stuck sensor", "传感器僵值"), value: $model.screenFlatline, range: 0...200, unit: L.text("rows", "行"),
                           help: L.text("A constant run at least this long is a stuck sensor; 0 turns the check off.", "至少这么长的恒定段视为传感器僵值；0 关闭该检查。"))
                DecimalRow(label: L.text("IQR fence", "IQR 围栏"), value: $model.screenIQRRule, unit: "× IQR",
                           help: L.text("Tukey fence multiplier; 0 leaves the robust outlier check off.", "Tukey 围栏倍数；0 关闭稳健离群检查。"))
                TextRow(label: L.text("Group column", "分组列"), placeholder: L.text("Column, e.g. ID", "列名，如 ID"), text: $model.screenGroup,
                        help: L.text("Order and flatline runs are read within each group, e.g. a station id; empty treats the table as one series.", "组内分别判断顺序与僵值，例如按站点 ID；留空则整表视为一条序列。"), width: 220)
                HStack(spacing: 10) {
                    ToggleChip(text: L.text("Flag out-of-range meteorology", "标记超范围气象"), on: model.screenMetBounds,
                               help: L.text("The library's default plausibility bounds for wind, temperature, humidity and pressure.", "库内置的风速、温度、湿度与气压合理性界限。")) { model.screenMetBounds.toggle() }
                    Spacer(minLength: 0)
                    Button { endEditing(); Task { await model.runScreen() } } label: { Label(L.text("Screen", "筛查"), systemImage: "checklist") }
                        .disabled(!model.canScreen)
                }
                if let s = model.screenSummary {
                    ScreenCountsGrid(summary: s, language: L)
                    HStack(spacing: 8) {
                        if let path = model.screenPath { PathChip(path: path, revealLabel: L.text("Show in Finder", "在访达中显示")) }
                        Caption(L.text("\(s.clean.formatted()) of \(s.rows.formatted()) rows kept", "保留 \(s.clean.formatted()) / \(s.rows.formatted()) 行"))
                    }
                    if !model.screenReading.isEmpty { MonoBlock(text: model.screenReading, maxHeight: 180) }
                } else {
                    Caption(L.text("Runs as a job and writes its own files; the working table is left as it is.", "作为任务运行并另写文件；工作表本身保持不变。"))
                }
            }
        }
    }

    private func lagStructure(_ table: TableSummary) -> some View {
        Card(L.text("Lag structure", "滞后结构"),
             subtitle: L.text("The target's ACF/PACF and, with a driver, the pre-whitened cross-correlation. Suggested lags are candidates, not a model choice.",
                              "目标的 ACF/PACF；选定驱动变量时给出预白化互相关。建议滞后只是候选，不是模型选择。")) {
            if model.target.isEmpty {
                Text(L.text("Choose a target on Model.", "请在“模型”页选择目标列。")).foregroundStyle(.secondary)
            } else {
                let drivers = table.numericFields.map(\.name).filter { $0 != model.target }
                ColumnMenuRow(label: L.text("Driver", "驱动变量"),
                              help: L.text("The CCF asks whether this column leads the target; none gives ACF/PACF only.", "互相关检验该列是否领先目标；选“无”只给 ACF/PACF。"),
                              selection: $model.lagDriver, columns: drivers, noneTitle: L.text("none", "无"))
                StepperRow(label: L.text("Maximum lag", "最大滞后"), value: $model.lagMaxLag, range: 1...240, unit: L.text("rows", "行"),
                           help: L.text("Lags (rows) examined either side; the significance band narrows as the record lengthens.", "两侧各检查的滞后行数；记录越长，显著性带越窄。"))
                StepperRow(label: L.text("AR order", "自回归阶数"), value: $model.lagMaxAR, range: 1...96,
                           help: L.text("The largest lag the PACF suggests as an autoregressive term.", "PACF 建议作为自回归项的最大滞后。"))
                DecimalRow(label: L.text("Significance", "显著性水平"), value: $model.lagAlpha,
                           help: L.text("The white-noise band and the suggested lags use this level.", "白噪声带与建议滞后使用该显著性水平。"))
                TextRow(label: L.text("Reindex", "重采样频率"), placeholder: "h", text: $model.lagFreq,
                        help: L.text("A pandas frequency (e.g. h, D) to resample onto before the analysis; empty keeps the record's own index.", "分析前重采样用的 pandas 频率（如 h、D）；留空保持原索引。"), mono: true, width: 120)
                HStack(spacing: 10) {
                    ToggleChip(text: L.text("Pre-whiten the CCF", "预白化互相关"), on: model.lagPrewhiten,
                               help: L.text("Box–Jenkins pre-whitening keeps shared seasonality from producing spurious peaks.", "Box–Jenkins 预白化避免共同季节性造成虚假峰值。")) { model.lagPrewhiten.toggle() }
                    Spacer(minLength: 0)
                    Button { endEditing(); Task { await model.runLag() } } label: { Label(L.text("Diagnose", "诊断"), systemImage: "waveform.path") }
                        .disabled(!model.canLag)
                }
                if let s = model.lagSummary {
                    Caption(L.text("\(s.n.formatted()) observations · white-noise band ±\(String(format: "%.3f", s.band))",
                                   "\(s.n.formatted()) 个观测 · 白噪声带 ±\(String(format: "%.3f", s.band))"))
                    LagCurveChart(title: L.text("Autocorrelation (ACF)", "自相关（ACF）"), points: model.lagACF)
                    LagCurveChart(title: L.text("Partial autocorrelation (PACF)", "偏自相关（PACF）"), points: model.lagPACF)
                    if !model.lagCCF.isEmpty {
                        LagCurveChart(title: L.text("Cross-correlation (CCF; a driver lead is a positive lag)", "互相关（CCF；驱动领先为正滞后）"), points: model.lagCCF, band: s.band)
                    }
                    let ar = s.targetARLags.map(String.init).joined(separator: ", ")
                    if !ar.isEmpty { Caption(L.text("Suggested AR lags: \(ar)", "建议自回归滞后：\(ar)")) }
                    if let d = s.driver, let peak = s.peakLag {
                        Caption(L.text("\(d) leads \(s.target) most strongly at lag \(peak).", "\(d) 在滞后 \(peak) 处对 \(s.target) 的领先最强。"))
                    }
                } else {
                    Caption(L.text("Runs as a job and writes the curves; the working table is left as it is.", "作为任务运行并写出曲线；工作表本身保持不变。"))
                }
            }
        }
    }

    private func imputation(_ table: TableSummary) -> some View {
        Card(L.text("Gap imputation", "缺失填补"),
             subtitle: L.text("Chronos fills one column's missing spans from the observed context either side, conditioned on the meteorology.",
                              "Chronos 利用缺口两侧的观测上下文、以气象为条件，填补某一列的缺失时段。")) {
            let choices = table.numericFields.map(\.name)
            if choices.isEmpty {
                Text(L.text("No numeric column to fill.", "没有可填补的数值列。")).foregroundStyle(.secondary)
            } else {
                ColumnMenuRow(label: L.text("Column", "列"), selection: $model.imputeColumn, columns: choices)
                if let f = table.numericFields.first(where: { $0.name == model.imputeColumn }) {
                    Caption(L.text("\(f.missing.formatted()) missing rows in this column.", "该列有 \(f.missing.formatted()) 行缺失。"))
                }
                SegmentRow(label: L.text("Direction", "方向"),
                           help: L.text("Roll across each gap from the observed context before it, after it, or both, blending by proximity to each edge.", "从缺口前、缺口后或两侧的观测上下文滚动预测，双向时按到两端的距离融合。"),
                           selection: $model.imputeDirection,
                           options: [("bidirectional", L.text("Both", "双向")), ("forward", L.text("Forward", "向前")), ("backward", L.text("Backward", "向后"))])
                StepperRow(label: L.text("Maximum gap", "最大缺口"), value: $model.imputeMaxGap, range: 0...8760, unit: L.text("rows", "行"),
                           help: L.text("Only spans no longer than this many steps are filled; 0 fills every gap.", "只填补不超过该步数的缺口；0 表示填补所有缺口。"))
                TextRow(label: L.text("Interval levels", "区间水平"), placeholder: "0.1,0.5,0.9", text: $model.imputeQuantiles,
                        help: L.text("Comma-separated lower, median and upper quantiles; empty keeps 0.1,0.5,0.9.", "逗号分隔的下、中、上分位数；留空用 0.1、0.5、0.9。"), mono: true, width: 180)
                HStack(spacing: 10) {
                    ToggleChip(text: L.text("Condition on the ticked meteorology", "以勾选的气象为条件"), on: model.imputeUseMet) { model.imputeUseMet.toggle() }
                    ToggleChip(text: L.text("Calibrate the intervals", "校准区间"), on: model.imputeCalibrate,
                               help: L.text("Split-conformal calibration of the emitted interval before it is written.", "写出前对区间做分割共形校准。")) { model.imputeCalibrate.toggle() }
                    Spacer(minLength: 0)
                    Button { endEditing(); Task { await model.runImpute() } } label: { Label(L.text("Impute", "填补"), systemImage: "bandage") }
                        .disabled(!model.canImpute)
                }
                if let s = model.imputeSeries {
                    let names = ["observed", "lower", "upper", "imputed"].filter { s.columns[$0] != nil }
                    SeriesChart(payload: s, names: names, language: L, context: ["observed", "lower", "upper"],
                                onPrintFigure: { model.openPrintFigure(kind: "imputation") })
                    HStack(spacing: 8) {
                        PathChip(path: s.path, revealLabel: L.text("Show in Finder", "在访达中显示"))
                        Caption(L.text("\(model.imputeFilled.formatted()) rows filled", "已填补 \(model.imputeFilled.formatted()) 行"))
                    }
                } else {
                    Caption(L.text("Runs as a job and writes its own file; the working table is left as it is.", "作为任务运行并另写文件；工作表本身保持不变。"))
                }
            }
        }
    }

    private var statistics: some View {
        Card(L.text("Statistics", "统计"),
             subtitle: model.statsRows > 0
                ? L.text("Every column over the \(model.statsRows.formatted()) rows kept.", "保留的 \(model.statsRows.formatted()) 行上各列的统计。")
                : L.text("Every column's count, missing share and spread.", "各列的计数、缺失比例与分布。")) {
            if model.columnStats.isEmpty { Text(L.text("Reading the table…", "正在读取表格…")).foregroundStyle(.secondary) }
            else { StatsGrid(rows: model.columnStats, language: L) }
        }
        .task(id: model.tableRevision) { await model.loadStats() }
    }
}

struct ScreenCountsGrid: View {
    let summary: ScreenSummary
    let language: Language
    private var rows: [(String, String, Int)] {
        [("flag_negative", language.text("Below range", "低于范围"), summary.count("flag_negative")),
         ("flag_above_max", language.text("Above range", "高于范围"), summary.count("flag_above_max")),
         ("flag_flatline", language.text("Stuck sensor", "传感器僵值"), summary.count("flag_flatline")),
         ("flag_iqr_outlier", language.text("IQR outliers", "IQR 离群"), summary.count("flag_iqr_outlier")),
         ("flag_met_bounds", language.text("Meteorology", "气象越界"), summary.count("flag_met_bounds")),
         ("flag_any", language.text("Any check", "任一检查"), summary.count("flag_any"))]
    }
    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 24, verticalSpacing: 6) {
            ForEach(rows, id: \.0) { r in
                GridRow { Text(r.1); Text(r.2.formatted()).monospacedDigit().gridColumnAlignment(.trailing) }
            }
        }.font(.callout)
    }
}

struct LagCurveChart: View {
    let title: String
    let points: [LagPoint]
    var band: Double?
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.callout.weight(.semibold)).foregroundStyle(.secondary)
            Chart {
                if let band {
                    RuleMark(y: .value("band", band)).foregroundStyle(Theme.baseline).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                    RuleMark(y: .value("band", -band)).foregroundStyle(Theme.baseline).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                }
                ForEach(points) { BarMark(x: .value("lag", $0.lag), y: .value("value", $0.value)).foregroundStyle(Theme.series1) }
            }
            .standardChartAxes(xCount: 6, yCount: 3, showXGrid: true)
            .frame(minHeight: 150).accessibilityLabel(title)
        }
    }
}

struct ProfileChart: View {
    let profile: CycleProfile
    private static let palette = [Theme.series1, Theme.series2, Theme.series3, Theme.series4, Theme.series5, Theme.series6]
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(ChemicalFormula.format(profile.label)).font(.callout.weight(.semibold)).foregroundStyle(Theme.text)
            Chart {
                ForEach(Array(profile.series.enumerated()), id: \.element.id) { sIdx, series in
                    let color = Self.palette[sIdx % Self.palette.count]
                    let label = ChemicalFormula.format(series.name)
                    ForEach(Array(profile.x.enumerated()), id: \.offset) { idx, bin in
                        if series.low.indices.contains(idx), series.high.indices.contains(idx),
                           let lo = series.low[idx], let hi = series.high[idx] {
                            AreaMark(x: .value("Bin", bin), yStart: .value("Low", lo), yEnd: .value("High", hi))
                                .foregroundStyle(color.opacity(0.16))
                        }
                        if series.mean.indices.contains(idx), let m = series.mean[idx] {
                            LineMark(x: .value("Bin", bin), y: .value("Mean", m), series: .value("Series", label))
                                .foregroundStyle(color)
                                .lineStyle(StrokeStyle(lineWidth: 1.6, lineJoin: .round))
                            PointMark(x: .value("Bin", bin), y: .value("Mean", m))
                                .foregroundStyle(color)
                                .symbolSize(22)
                        }
                    }
                }
            }
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: min(profile.x.count, 8))) { _ in
                    AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.75)).foregroundStyle(Theme.plotBorder)
                    AxisValueLabel().font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 0.6)).foregroundStyle(Theme.gridline)
                    AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.75)).foregroundStyle(Theme.plotBorder)
                    AxisValueLabel().font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
                }
            }
            .publicationPlotFrame()
            .chartLegend(.hidden).frame(height: 150)
        }
    }
}

struct StatsGrid: View {
    let rows: [ColumnStats]
    let language: Language
    var body: some View {
        ScrollView(.horizontal) {
            Grid(alignment: .trailing, horizontalSpacing: 16, verticalSpacing: 5) {
                GridRow {
                    Text(language.text("Column", "列")).gridColumnAlignment(.leading)
                    Text(language.text("Values", "有效值")); Text(language.text("Missing", "缺失"))
                    Text(language.text("Mean", "均值")); Text("SD"); Text(language.text("Min", "最小"))
                    Text("25 %"); Text(language.text("Median", "中位数")); Text("75 %"); Text(language.text("Max", "最大"))
                }.font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                Divider()
                ForEach(rows) { r in
                    GridRow {
                        Text(r.name).font(.callout.monospaced()).gridColumnAlignment(.leading)
                        Text(r.values.formatted()).font(.callout.monospacedDigit())
                        Text(String(format: "%.1f %%", r.missingPct)).font(.callout.monospacedDigit())
                        num(r.mean); num(r.sd); num(r.minimum); num(r.q25); num(r.median); num(r.q75); num(r.maximum)
                    }
                }
            }.padding(12)
        }.frame(maxWidth: .infinity, alignment: .leading).well()
    }
    private func num(_ v: Double?) -> some View { Text(v.map { String(format: "%.4g", $0) } ?? "—").font(.callout.monospacedDigit()) }
}

struct RoleLabel: View {
    let role: String
    let language: Language
    var body: some View {
        let (word, color): (String, Color) = switch role {
        case "target": (language.text("target", "目标"), Theme.accent)
        case "met": (language.text("met", "气象"), Theme.series3)
        case "time": (language.text("time", "时间"), Theme.series2)
        default: (language.text("other", "其他"), Theme.context)
        }
        HStack(spacing: 6) { Circle().fill(color).frame(width: 7, height: 7); Text(word) }
            .accessibilityElement(children: .combine)
    }
}

struct MissingLabel: View {
    let missing, rows: Int
    var body: some View {
        if missing == 0 {
            Text("0").foregroundStyle(.secondary).monospacedDigit()
        } else {
            let share = rows > 0 ? 100 * Double(missing) / Double(rows) : 0
            HStack(spacing: 4) {
                if share >= 20 { Image(systemName: Tone.warning.symbol).foregroundStyle(Theme.warning) }
                Text("\(missing.formatted()) (\(String(format: "%.1f", share)) %)").monospacedDigit()
            }
        }
    }
}

struct PreviewGrid: View {
    let columns: [String]
    let rows: [[String: JSONValue]]
    let language: Language
    @State private var sort: (column: String, ascending: Bool)?

    private var orderedRows: [[String: JSONValue]] {
        sort.map { Self.ordered(rows, column: $0.column, ascending: $0.ascending) } ?? rows
    }

    static func ordered(_ rows: [[String: JSONValue]], column: String, ascending: Bool) -> [[String: JSONValue]] {
        rows.sorted { a, b in
            let av = a[column], bv = b[column]
            let aNil = isNil(av), bNil = isNil(bv)
            if aNil != bNil { return bNil }
            if aNil { return false }
            let cmp = compare(av, bv)
            return ascending ? cmp < 0 : cmp > 0
        }
    }

    private static func isNil(_ v: JSONValue?) -> Bool {
        switch v { case .none, .some(.null): true; default: false }
    }
    private static func compare(_ a: JSONValue?, _ b: JSONValue?) -> Int {
        if let x = a?.doubleValue, let y = b?.doubleValue { return x < y ? -1 : (x > y ? 1 : 0) }
        let r = CellText.format(a).localizedStandardCompare(CellText.format(b))
        return r == .orderedAscending ? -1 : (r == .orderedDescending ? 1 : 0)
    }

    var body: some View {
        ScrollView(.horizontal) {
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 5) {
                GridRow {
                    ForEach(columns, id: \.self) { name in
                        Button {
                            sort = sort?.column == name ? (name, !(sort!.ascending)) : (name, true)
                        } label: {
                            HStack(spacing: 3) {
                                Text(name).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                                if sort?.column == name {
                                    Image(systemName: sort?.ascending == true ? "chevron.up" : "chevron.down")
                                        .font(.caption2).foregroundStyle(Theme.accent)
                                }
                            }
                        }.buttonStyle(.plain).help(language.text("Sort by this column", "按此列排序")).gridColumnAlignment(.trailing)
                    }
                }
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(Array(orderedRows.enumerated()), id: \.offset) { _, row in
                    GridRow {
                        ForEach(columns, id: \.self) { name in
                            Text(CellText.format(row[name])).font(.callout.monospacedDigit()).lineLimit(1)
                        }
                    }
                }
            }.textSelection(.enabled).padding(12)
        }
        .frame(maxWidth: .infinity, alignment: .leading).well()
        .contextMenu {
            Button(language.text("Copy rows", "复制行")) {
                let lines = [columns.joined(separator: "\t")] + orderedRows.map { r in columns.map { CellText.format(r[$0]) }.joined(separator: "\t") }
                NSPasteboard.general.clearContents(); NSPasteboard.general.setString(lines.joined(separator: "\n"), forType: .string)
            }
        }
    }
}

enum CellText {
    static func format(_ value: JSONValue?) -> String {
        switch value {
        case .none, .some(.null), .some(.array), .some(.object): "—"
        case let .some(.string(t)): t
        case let .some(.bool(f)): f ? "true" : "false"
        case let .some(.int(n)): String(n)
        case let .some(.double(n)): n.rounded() == n && abs(n) < 1e12 ? String(Int(n)) : String(format: "%.4g", n)
        }
    }
}

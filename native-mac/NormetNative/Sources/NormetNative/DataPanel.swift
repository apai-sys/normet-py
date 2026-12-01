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
                columns(table)
                if !table.preview.isEmpty {
                    Card(
                        language.text("First rows", "前几行"),
                        subtitle: language.text(
                            "\(table.preview.count) of \(table.rows.formatted())",
                            "共 \(table.rows.formatted()) 行，显示前 \(table.preview.count) 行")
                    ) {
                        PreviewGrid(columns: table.columns, rows: table.preview)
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
        }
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
/// columns.
struct PreviewGrid: View {
    let columns: [String]
    let rows: [[String: JSONValue]]

    var body: some View {
        ScrollView(.horizontal) {
            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 5) {
                GridRow {
                    ForEach(columns, id: \.self) { name in
                        Text(name)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(Theme.mutedText)
                            .gridColumnAlignment(.trailing)
                    }
                }
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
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

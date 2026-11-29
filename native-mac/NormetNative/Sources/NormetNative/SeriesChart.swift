import Charts
import SwiftUI

/// One drawn point of one series.
struct ChartRow: Identifiable, Sendable, Equatable {
    var id: String { "\(series)#\(index)" }
    var series: String
    var index: Int
    var value: Double
}

extension SeriesPayload {
    /// The rows a chart draws for *names*, one series per name, in file order.
    ///
    /// Points are laid out by their index in the file, not by timestamp: a record
    /// with a gap keeps the gap's width instead of compressing it, which is what
    /// the eye reads a gap as.
    func rows(_ names: [String]) -> [ChartRow] {
        var out: [ChartRow] = []
        for name in names {
            guard let values = columns[name] else { continue }
            for (index, value) in values.enumerated() {
                guard let value else { continue }
                out.append(ChartRow(series: name, index: index, value: value))
            }
        }
        return out
    }

    /// The names worth drawing: the first few that carry numbers.
    func drawable(_ preferred: [String], limit: Int = 3) -> [String] {
        let present = preferred.filter { columns[$0] != nil }
        if !present.isEmpty { return Array(present.prefix(limit)) }
        return Array(columns.keys.sorted().prefix(limit))
    }
}

/// A result file's series as a native chart.
struct SeriesChart: View {
    var payload: SeriesPayload
    var names: [String]
    var language: Language

    private var rows: [ChartRow] { payload.rows(names) }

    private var yTitle: String {
        rows.contains { $0.series.contains("normalised") }
            ? language.text("concentration", "浓度")
            : language.text("value", "数值")
    }

    var body: some View {
        Chart(rows) { row in
            LineMark(
                x: .value("index", row.index),
                y: .value("value", row.value)
            )
            .foregroundStyle(by: .value("series", row.series))
            .interpolationMethod(.linear)
            .lineStyle(StrokeStyle(lineWidth: 1.1))
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 6)) { _ in
                AxisGridLine()
                AxisTick()
            }
        }
        .chartYAxisLabel(yTitle)
        .chartLegend(position: .top, alignment: .leading)
        .frame(minHeight: 240)
    }
}

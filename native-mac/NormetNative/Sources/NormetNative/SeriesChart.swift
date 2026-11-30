import Charts
import SwiftUI

/// One drawn point of one series.
struct ChartRow: Identifiable, Sendable, Equatable {
    var id: String { "\(series)#\(index)" }
    var series: String
    var index: Int
    var value: Double
}

/// Pure, view-free pointer lookup and readout helpers for time-series charts.
enum SeriesChartLookup {
    static func pointCount(_ payload: SeriesPayload, names: [String]) -> Int {
        let maxCol = names.compactMap { payload.columns[$0]?.count }.max() ?? 0
        return max(payload.x.count, maxCol)
    }

    static func nearestIndex(to xValue: Double, count: Int) -> Int? {
        guard count > 0, xValue.isFinite else { return nil }
        let rounded = Int(xValue.rounded())
        return min(max(rounded, 0), count - 1)
    }

    static func xLabel(_ payload: SeriesPayload, at index: Int) -> String {
        guard payload.x.indices.contains(index) else { return "#\(index)" }
        let raw = payload.x[index]
        guard !raw.isEmpty else { return "#\(index)" }
        // Trim full ISO-8601 down to readable minute precision when possible.
        if raw.count >= 16, raw.contains("T") {
            return String(raw.prefix(16)).replacingOccurrences(of: "T", with: " ")
        }
        return raw
    }

    static func readout(_ payload: SeriesPayload, names: [String], at index: Int) -> String {
        var parts = [xLabel(payload, at: index)]
        for name in names {
            if let col = payload.columns[name], col.indices.contains(index), let v = col[index] {
                let short = name.hasSuffix("_normalised") ? "norm" : name
                parts.append("\(short): \(v.formatted(.number.precision(.significantDigits(1...4))))")
            }
        }
        return parts.joined(separator: "  ·  ")
    }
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

/// A result file's series as an interactive native chart with pointer crosshair readout.
struct SeriesChart: View {
    var payload: SeriesPayload
    var names: [String]
    var language: Language

    private var rows: [ChartRow] { payload.rows(names) }
    private var totalCount: Int { SeriesChartLookup.pointCount(payload, names: names) }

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
            .lineStyle(StrokeStyle(lineWidth: 1.2))
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 6)) { mark in
                AxisGridLine()
                AxisTick()
                AxisValueLabel {
                    if let idx = mark.as(Int.self) {
                        let lbl = SeriesChartLookup.xLabel(payload, at: idx)
                        Text(lbl.count > 10 ? String(lbl.prefix(10)) : lbl)
                            .font(.caption2.monospacedDigit())
                    }
                }
            }
        }
        .chartYAxisLabel(yTitle)
        .chartLegend(position: .top, alignment: .leading)
        .chartOverlay { proxy in
            SeriesChartPointer(proxy: proxy, payload: payload, names: names, count: totalCount)
        }
        .frame(minHeight: 240)
    }
}

private struct SeriesChartPointer: View {
    let proxy: ChartProxy
    let payload: SeriesPayload
    let names: [String]
    let count: Int
    @State private var hoverIndex: Int?

    var body: some View {
        GeometryReader { geometry in
            if let anchor = proxy.plotFrame {
                let plot = geometry[anchor]
                Color.clear
                    .contentShape(Rectangle())
                    .onContinuousHover { phase in
                        switch phase {
                        case .active(let location):
                            if plot.contains(location),
                                let xVal: Double = proxy.value(atX: location.x - plot.minX)
                            {
                                hoverIndex = SeriesChartLookup.nearestIndex(to: xVal, count: count)
                            } else {
                                hoverIndex = nil
                            }
                        case .ended:
                            hoverIndex = nil
                        }
                    }
                if let idx = hoverIndex, let xPos = proxy.position(forX: idx) {
                    Rectangle()
                        .fill(Theme.crosshair)
                        .frame(width: 1, height: plot.height)
                        .position(x: plot.minX + xPos, y: plot.midY)
                        .allowsHitTesting(false)
                    Text(SeriesChartLookup.readout(payload, names: names, at: idx))
                        .font(.caption.monospacedDigit())
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(.regularMaterial, in: Capsule())
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                        .padding(.top, 4)
                        .padding(.trailing, 6)
                        .allowsHitTesting(false)
                }
            }
        }
    }
}

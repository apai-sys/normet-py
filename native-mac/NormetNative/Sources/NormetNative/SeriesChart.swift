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

/// How one series is drawn: its colour follows its place among the series that carry
/// the result; the series they are read against stay grey.
struct SeriesStyle: Equatable {
    var color: Color
    var width: CGFloat
    var dash: [CGFloat]

    static func resolve(
        _ names: [String], context: Set<String>, dashed: Set<String>
    ) -> [String: SeriesStyle] {
        let palette = [Theme.series1, Theme.series2, Theme.series3]
        var slot = 0
        var quiet = 0
        var styles: [String: SeriesStyle] = [:]
        for name in names {
            if context.contains(name) {
                styles[name] = SeriesStyle(
                    color: Theme.context, width: 1.1,
                    dash: quiet > 0 || dashed.contains(name) ? [3, 3] : [])
                quiet += 1
            } else {
                styles[name] = SeriesStyle(
                    color: palette[slot % palette.count], width: 1.6,
                    dash: dashed.contains(name) ? [5, 3] : [])
                slot += 1
            }
        }
        return styles
    }
}

/// A result file's series as an interactive native chart with pointer crosshair readout.
struct SeriesChart: View {
    /// The series a result is read against.
    static let referenceNames: Set<String> = ["observed", "factual"]

    var payload: SeriesPayload
    var names: [String]
    var language: Language
    var context: Set<String> = SeriesChart.referenceNames
    var dashed: Set<String> = []

    private var totalCount: Int { SeriesChartLookup.pointCount(payload, names: names) }

    private var styles: [String: SeriesStyle] {
        SeriesStyle.resolve(names, context: context, dashed: dashed)
    }

    /// The references first, so the result is drawn on top of them.
    private var drawOrder: [String] {
        names.filter { context.contains($0) } + names.filter { !context.contains($0) }
    }

    var body: some View {
        let styles = self.styles
        VStack(alignment: .leading, spacing: 10) {
            if names.count > 1 { legend(styles) }
            Chart {
                ForEach(drawOrder, id: \.self) { name in
                    ForEach(payload.rows([name])) { row in
                        LineMark(
                            x: .value("index", row.index),
                            y: .value("value", row.value),
                            series: .value("series", name)
                        )
                        .foregroundStyle(styles[name]?.color ?? Theme.series1)
                        .lineStyle(
                            StrokeStyle(
                                lineWidth: styles[name]?.width ?? 1.4, lineJoin: .round,
                                dash: styles[name]?.dash ?? []))
                        .interpolationMethod(.linear)
                    }
                }
            }
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: 6)) { mark in
                    AxisTick(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.baseline)
                    AxisValueLabel {
                        if let idx = mark.as(Int.self), payload.x.indices.contains(idx) {
                            let lbl = SeriesChartLookup.xLabel(payload, at: idx)
                            Text(lbl.count > 10 ? String(lbl.prefix(10)) : lbl)
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(Theme.mutedText)
                        }
                    }
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                        .foregroundStyle(Theme.gridline)
                    AxisValueLabel()
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(Theme.mutedText)
                }
            }
            .chartXScale(domain: 0...max(totalCount - 1, 1))
            .chartLegend(.hidden)
            .chartOverlay { proxy in
                SeriesChartPointer(
                    proxy: proxy, payload: payload, names: names, count: totalCount,
                    styles: styles)
            }
            .frame(minHeight: 260)
            .accessibilityLabel(names.joined(separator: ", "))
        }
    }

    private func legend(_ styles: [String: SeriesStyle]) -> some View {
        Flow(spacing: 14) {
            ForEach(names, id: \.self) { name in
                HStack(spacing: 6) {
                    LineSwatch(style: styles[name] ?? SeriesStyle(color: Theme.series1, width: 1.6, dash: []))
                    Text(name).font(.caption).foregroundStyle(Theme.mutedText)
                }
                .accessibilityElement(children: .combine)
            }
        }
    }
}

/// A short stroke drawn the way its series is, for the legend and the readout.
struct LineSwatch: View {
    let style: SeriesStyle

    var body: some View {
        Path { path in
            path.move(to: CGPoint(x: 0, y: 4))
            path.addLine(to: CGPoint(x: 18, y: 4))
        }
        .stroke(style.color, style: StrokeStyle(lineWidth: max(style.width, 2), dash: style.dash))
        .frame(width: 18, height: 8)
    }
}

private struct SeriesChartPointer: View {
    let proxy: ChartProxy
    let payload: SeriesPayload
    let names: [String]
    let count: Int
    let styles: [String: SeriesStyle]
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
                    ForEach(names, id: \.self) { name in
                        if let values = payload.columns[name], values.indices.contains(idx),
                            let value = values[idx], let yPos = proxy.position(forY: value)
                        {
                            Circle()
                                .fill(styles[name]?.color ?? Theme.series1)
                                .frame(width: 8, height: 8)
                                .overlay { Circle().strokeBorder(Theme.card, lineWidth: 2) }
                                .position(x: plot.minX + xPos, y: plot.minY + yPos)
                                .allowsHitTesting(false)
                        }
                    }
                    Text(SeriesChartLookup.readout(payload, names: names, at: idx))
                        .font(.caption.monospacedDigit())
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(.regularMaterial, in: Capsule())
                        .overlay { Capsule().strokeBorder(Theme.hairline) }
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                        .padding(.top, 4)
                        .padding(.trailing, 6)
                        .allowsHitTesting(false)
                }
            }
        }
    }
}

import Charts
import SwiftUI

struct ChartRow: Identifiable, Sendable, Equatable {
    var id: String { "\(series)#\(index)" }
    var series: String, index: Int, value: Double
}

/// View-free pointer lookup and readout helpers for time-series charts.
enum SeriesChartLookup {
    static func pointCount(_ payload: SeriesPayload, names: [String]) -> Int {
        max(payload.x.count, names.compactMap { payload.columns[$0]?.count }.max() ?? 0)
    }

    static func nearestIndex(to xValue: Double, count: Int) -> Int? {
        guard count > 0, xValue.isFinite else { return nil }
        return min(max(Int(xValue.rounded()), 0), count - 1)
    }

    static func xLabel(_ payload: SeriesPayload, at index: Int) -> String {
        guard payload.x.indices.contains(index), !payload.x[index].isEmpty else { return "#\(index)" }
        let raw = payload.x[index]
        return (raw.count >= 16 && raw.contains("T")) ? String(raw.prefix(16)).replacingOccurrences(of: "T", with: " ") : raw
    }

    static func readout(_ payload: SeriesPayload, names: [String], at index: Int) -> String {
        var parts = [xLabel(payload, at: index)]
        for name in names {
            if let col = payload.columns[name], col.indices.contains(index), let v = col[index] {
                parts.append("\(name.hasSuffix("_normalised") ? "norm" : name): \(v.formatted(.number.precision(.significantDigits(1...4))))")
            }
        }
        return parts.joined(separator: "  ·  ")
    }
}

extension SeriesPayload {
    func rows(_ names: [String]) -> [ChartRow] {
        names.flatMap { name -> [ChartRow] in
            (columns[name] ?? []).enumerated().compactMap { i, v in v.map { ChartRow(series: name, index: i, value: $0) } }
        }
    }

    func drawable(_ preferred: [String], limit: Int = 3) -> [String] {
        let present = preferred.filter { columns[$0] != nil }
        return Array((present.isEmpty ? columns.keys.sorted() : present).prefix(limit))
    }
}

struct SeriesStyle: Equatable {
    var color: Color, width: CGFloat, dash: [CGFloat]

    static func resolve(_ names: [String], context: Set<String>, dashed: Set<String>) -> [String: SeriesStyle] {
        let palette = [Theme.series1, Theme.series2, Theme.series3]
        var slot = 0, quiet = 0, styles: [String: SeriesStyle] = [:]
        for name in names {
            if context.contains(name) {
                styles[name] = SeriesStyle(color: Theme.context, width: 1.1, dash: quiet > 0 || dashed.contains(name) ? [3, 3] : [])
                quiet += 1
            } else {
                styles[name] = SeriesStyle(color: palette[slot % palette.count], width: 1.6, dash: dashed.contains(name) ? [5, 3] : [])
                slot += 1
            }
        }
        return styles
    }
}

struct SeriesChart: View {
    static let referenceNames: Set<String> = ["observed", "factual"]
    var payload: SeriesPayload, names: [String], language: Language
    var context: Set<String> = SeriesChart.referenceNames, dashed: Set<String> = []

    private var totalCount: Int { SeriesChartLookup.pointCount(payload, names: names) }
    private var styles: [String: SeriesStyle] { SeriesStyle.resolve(names, context: context, dashed: dashed) }
    private var drawOrder: [String] { names.filter(context.contains) + names.filter { !context.contains($0) } }

    var body: some View {
        let styles = self.styles
        VStack(alignment: .leading, spacing: 10) {
            if names.count > 1 {
                Flow(spacing: 14) {
                    ForEach(names, id: \.self) { name in
                        HStack(spacing: 6) {
                            LineSwatch(style: styles[name] ?? SeriesStyle(color: Theme.series1, width: 1.6, dash: []))
                            Text(name).font(.caption).foregroundStyle(Theme.mutedText)
                        }.accessibilityElement(children: .combine)
                    }
                }
            }
            Chart {
                ForEach(drawOrder, id: \.self) { name in
                    ForEach(payload.rows([name])) { row in
                        LineMark(x: .value("index", row.index), y: .value("value", row.value), series: .value("series", name))
                            .foregroundStyle(styles[name]?.color ?? Theme.series1)
                            .lineStyle(StrokeStyle(lineWidth: styles[name]?.width ?? 1.4, lineJoin: .round, dash: styles[name]?.dash ?? []))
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
                            Text(lbl.count > 10 ? String(lbl.prefix(10)) : lbl).font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
                        }
                    }
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.gridline)
                    AxisValueLabel().font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
                }
            }
            .chartXScale(domain: 0...max(totalCount - 1, 1)).chartLegend(.hidden)
            .chartOverlay { SeriesChartPointer(proxy: $0, payload: payload, names: names, count: totalCount, styles: styles) }
            .frame(minHeight: 260).accessibilityLabel(names.joined(separator: ", "))
        }
    }
}

struct LineSwatch: View {
    let style: SeriesStyle
    var body: some View {
        Path { $0.move(to: CGPoint(x: 0, y: 4)); $0.addLine(to: CGPoint(x: 18, y: 4)) }
            .stroke(style.color, style: StrokeStyle(lineWidth: max(style.width, 2), dash: style.dash))
            .frame(width: 18, height: 8)
    }
}

private struct SeriesChartPointer: View {
    let proxy: ChartProxy, payload: SeriesPayload, names: [String], count: Int, styles: [String: SeriesStyle]
    @State private var hoverIndex: Int?

    var body: some View {
        GeometryReader { geo in
            if let anchor = proxy.plotFrame {
                let plot = geo[anchor]
                Color.clear.contentShape(Rectangle()).onContinuousHover { phase in
                    if case .active(let loc) = phase, plot.contains(loc), let x: Double = proxy.value(atX: loc.x - plot.minX) {
                        hoverIndex = SeriesChartLookup.nearestIndex(to: x, count: count)
                    } else { hoverIndex = nil }
                }
                if let idx = hoverIndex, let xPos = proxy.position(forX: idx) {
                    Rectangle().fill(Theme.crosshair).frame(width: 1, height: plot.height).position(x: plot.minX + xPos, y: plot.midY).allowsHitTesting(false)
                    ForEach(names, id: \.self) { name in
                        if let vals = payload.columns[name], vals.indices.contains(idx), let v = vals[idx], let yPos = proxy.position(forY: v) {
                            Circle().fill(styles[name]?.color ?? Theme.series1).frame(width: 8, height: 8)
                                .overlay { Circle().strokeBorder(Theme.card, lineWidth: 2) }
                                .position(x: plot.minX + xPos, y: plot.minY + yPos).allowsHitTesting(false)
                        }
                    }
                    Text(SeriesChartLookup.readout(payload, names: names, at: idx))
                        .font(.caption.monospacedDigit()).padding(.horizontal, 10).padding(.vertical, 5)
                        .background(.regularMaterial, in: Capsule()).overlay { Capsule().strokeBorder(Theme.hairline) }
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing).padding(.top, 4).padding(.trailing, 6)
                        .allowsHitTesting(false)
                }
            }
        }
    }
}

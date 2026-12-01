import Charts
import SwiftUI

/// Partial dependence as small multiples: one panel a variable, each on its own x axis
/// and all on one y axis, so the panels' slopes compare.
struct PDPGrid: View {
    let curves: [PDPCurve]
    let language: Language

    var body: some View {
        let domain = PDPCurve.sharedDomain(curves)
        TileGrid(minimum: 250) {
            ForEach(curves) { curve in
                PDPChart(curve: curve, domain: domain, language: language)
            }
        }
    }
}

/// One variable's response: the mean as a line, one standard deviation as a wash.
struct PDPChart: View {
    let curve: PDPCurve
    let domain: ClosedRange<Double>
    let language: Language
    @State private var hovered: Int?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(curve.variable).font(.callout.weight(.semibold))
                Spacer(minLength: 0)
                Text(readout)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            chart.frame(height: 125)
        }
        .padding(10)
        .well()
        .accessibilityElement(children: .combine)
        .accessibilityLabel(
            language.text(
                "Partial dependence on \(curve.variable)", "\(curve.variable) 的部分依赖"))
    }

    /// The point under the pointer, else the span of the mean.
    private var readout: String {
        if let index = hovered, curve.x.indices.contains(index) {
            return "\(number(curve.x[index])) → \(number(curve.mean[index])) ± \(number(curve.std[index]))"
        }
        guard let low = curve.mean.min(), let high = curve.mean.max() else { return "" }
        return language.text(
            "mean \(number(low)) – \(number(high))", "均值 \(number(low)) – \(number(high))")
    }

    private var chart: some View {
        Chart {
            ForEach(curve.x.indices, id: \.self) { index in
                AreaMark(
                    x: .value("x", curve.x[index]),
                    yStart: .value("low", curve.mean[index] - curve.std[index]),
                    yEnd: .value("high", curve.mean[index] + curve.std[index])
                )
                .foregroundStyle(Theme.series1.opacity(0.14))
                LineMark(
                    x: .value("x", curve.x[index]),
                    y: .value("mean", curve.mean[index])
                )
                .foregroundStyle(Theme.series1)
                .lineStyle(StrokeStyle(lineWidth: 2, lineJoin: .round))
            }
            if let index = hovered, curve.x.indices.contains(index) {
                RuleMark(x: .value("x", curve.x[index]))
                    .foregroundStyle(Theme.crosshair)
                    .lineStyle(StrokeStyle(lineWidth: 1))
                PointMark(
                    x: .value("x", curve.x[index]), y: .value("mean", curve.mean[index])
                )
                .foregroundStyle(Theme.series1)
                .symbolSize(60)
            }
        }
        .chartXScale(domain: curve.xDomain)
        .chartYScale(domain: domain)
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 4)) { _ in
                AxisTick(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.baseline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .chartOverlay { proxy in
            GeometryReader { geometry in
                Color.clear
                    .contentShape(Rectangle())
                    .onContinuousHover { phase in
                        guard case .active(let location) = phase, let anchor = proxy.plotFrame,
                            let value: Double = proxy.value(
                                atX: location.x - geometry[anchor].minX)
                        else {
                            hovered = nil
                            return
                        }
                        hovered = curve.nearestIndex(to: value)
                    }
            }
        }
    }

    private func number(_ value: Double) -> String {
        value.formatted(.number.precision(.significantDigits(1...3)))
    }
}

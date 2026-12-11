import Charts
import Foundation
import SwiftUI

enum PDPChartFormat {
    private static let weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    private static let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    static func xTick(_ value: Double, variable: String, domain: ClosedRange<Double>) -> String {
        let key = variable.trimmingCharacters(in: .whitespaces).lowercased()
        let span = domain.upperBound - domain.lowerBound
        if (key == "date_unix" || key.contains("unix")), domain.lowerBound >= 1e8, domain.upperBound <= 5e9 {
            let date = Date(timeIntervalSince1970: value)
            var cal = Calendar(identifier: .gregorian)
            cal.timeZone = TimeZone(secondsFromGMT: 0)!
            let y = cal.component(.year, from: date)
            let m = cal.component(.month, from: date)
            let d = cal.component(.day, from: date)
            return span > 45 * 86_400 ? String(format: "%04d-%02d", y, m) : String(format: "%02d-%02d", m, d)
        }
        if ["weekday", "day_of_week", "dow"].contains(key), span <= 7.5 {
            let base = domain.lowerBound >= 0.5 ? 1 : 0
            let idx = Int(value.rounded()) - base
            if weekdays.indices.contains(idx) { return weekdays[idx] }
        }
        if key == "month", domain.lowerBound >= 0.5, domain.upperBound <= 12.5 {
            let idx = Int(value.rounded()) - 1
            if months.indices.contains(idx) { return months[idx] }
        }
        if key == "hour", domain.lowerBound >= -0.5, domain.upperBound <= 24.5 {
            return "\(Int(value.rounded()))"
        }
        if ["wd", "wind_direction", "winddir", "wdir"].contains(key), span > 90 {
            return "\(Int(value.rounded()))°"
        }
        let mag = abs(value)
        if mag >= 1e6 { return String(format: "%.2gM", value / 1e6) }
        if mag >= 1e4 { return String(format: "%.3gk", value / 1e3) }
        if mag > 0 && mag < 1e-2 { return String(format: "%.1e", value) }
        return value.formatted(.number.precision(.significantDigits(1...3)))
    }
}

struct PDPGrid: View {
    let curves: [PDPCurve], language: Language
    var body: some View {
        let domain = PDPCurve.sharedDomain(curves)
        TileGrid(minimum: 250) { ForEach(curves) { PDPChart(curve: $0, domain: domain, language: language) } }
    }
}

struct PDPChart: View {
    let curve: PDPCurve, domain: ClosedRange<Double>, language: Language
    @State private var hovered: Int?

    var body: some View {
        let xDom = curve.xDomain
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(ChemicalFormula.format(curve.variable)).font(.callout.weight(.semibold)); Spacer(minLength: 0)
                Text(readout).font(.caption.monospacedDigit()).foregroundStyle(Theme.mutedText).lineLimit(1).minimumScaleFactor(0.8)
            }
            Chart {
                ForEach(curve.x.indices, id: \.self) { i in
                    AreaMark(x: .value("x", curve.x[i]), yStart: .value("low", curve.mean[i] - curve.std[i]), yEnd: .value("high", curve.mean[i] + curve.std[i]))
                        .foregroundStyle(Theme.series1.opacity(0.14))
                    LineMark(x: .value("x", curve.x[i]), y: .value("mean", curve.mean[i]))
                        .foregroundStyle(Theme.series1).lineStyle(StrokeStyle(lineWidth: 2, lineJoin: .round))
                }
                if let i = hovered, curve.x.indices.contains(i) {
                    RuleMark(x: .value("x", curve.x[i])).foregroundStyle(Theme.crosshair).lineStyle(StrokeStyle(lineWidth: 1))
                    PointMark(x: .value("x", curve.x[i]), y: .value("mean", curve.mean[i])).foregroundStyle(Theme.series1).symbolSize(60)
                }
            }
            .chartXScale(domain: xDom).chartYScale(domain: domain)
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: 4)) { mark in
                    AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.75)).foregroundStyle(Theme.plotBorder)
                    AxisValueLabel {
                        if let v = mark.as(Double.self) {
                            Text(PDPChartFormat.xTick(v, variable: curve.variable, domain: xDom))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(Theme.mutedText)
                                .lineLimit(1)
                                .fixedSize()
                        }
                    }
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
            .chartOverlay { proxy in
                GeometryReader { geo in
                    Color.clear.contentShape(Rectangle()).onContinuousHover { phase in
                        guard case .active(let loc) = phase, let anchor = proxy.plotFrame,
                              let v: Double = proxy.value(atX: loc.x - geo[anchor].minX) else { hovered = nil; return }
                        hovered = curve.nearestIndex(to: v)
                    }
                }
            }
            .frame(height: 125)
        }
        .padding(10).well().accessibilityElement(children: .combine)
        .accessibilityLabel(language.text("Partial dependence on \(curve.variable)", "\(curve.variable) 的部分依赖"))
    }

    private var readout: String {
        if let i = hovered, curve.x.indices.contains(i) {
            let xText = PDPChartFormat.xTick(curve.x[i], variable: curve.variable, domain: curve.xDomain)
            return "\(xText) → \(fmt(curve.mean[i])) ± \(fmt(curve.std[i]))"
        }
        guard let low = curve.mean.min(), let high = curve.mean.max() else { return "" }
        return language.text("mean \(fmt(low)) – \(fmt(high))", "均值 \(fmt(low)) – \(fmt(high))")
    }

    private func fmt(_ v: Double) -> String { v.formatted(.number.precision(.significantDigits(1...3))) }
}

import Charts
import SwiftUI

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
            .chartXScale(domain: curve.xDomain).chartYScale(domain: domain)
            .standardChartAxes(xCount: 4, yCount: 4)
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
        if let i = hovered, curve.x.indices.contains(i) { return "\(fmt(curve.x[i])) → \(fmt(curve.mean[i])) ± \(fmt(curve.std[i]))" }
        guard let low = curve.mean.min(), let high = curve.mean.max() else { return "" }
        return language.text("mean \(fmt(low)) – \(fmt(high))", "均值 \(fmt(low)) – \(fmt(high))")
    }

    private func fmt(_ v: Double) -> String { v.formatted(.number.precision(.significantDigits(1...3))) }
}

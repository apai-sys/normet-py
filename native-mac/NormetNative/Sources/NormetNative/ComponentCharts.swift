import Charts
import SwiftUI

/// A decomposition's components as small multiples on one time axis: for an emission
/// split one panel a time scale, for a meteorological one the total influence and the
/// contributions picked from their ranking.
struct ComponentCards: View {
    @Bindable var model: AppModel
    let payload: ComponentPayload

    private var language: Language { model.language }

    var body: some View {
        switch payload.kind {
        case "emission": emission
        case "meteorology": meteorology
        default: EmptyView()
        }
    }

    // MARK: Emission

    @ViewBuilder private var emission: some View {
        let slow = payload.components.filter { $0.role != "remainder" }
        let remainder = payload.components.filter { $0.role == "remainder" }
        if !payload.components.isEmpty || !payload.cycles.isEmpty {
            Card(
                language.text("Time-scale components", "各时间尺度分量"),
                subtitle: language.text(
                    "Each panel has its own scale. σ is the component's spread over every row.",
                    "各分图纵轴独立；σ 为该分量在全部数据行上的标准差。")
            ) {
                if payload.confounded {
                    Notice(
                        language.text(
                            "Under a year of record, the trend and the annual cycle cannot be told apart",
                            "记录不足一年，趋势与年周期无法区分"),
                        message: language.text(
                            "Their split is a convention: read the two panels as their sum.",
                            "两者的拆分只是形式上的约定：请把这两个分图合并解读。"),
                        tone: .warning)
                }
                ForEach(slow) { panel($0) }
                if !payload.cycles.isEmpty {
                    TileGrid(minimum: 320) {
                        ForEach(payload.cycles) { CycleChart(cycle: $0, language: language) }
                    }
                }
                ForEach(remainder) { panel($0) }
            }
        }
    }

    // MARK: Meteorology

    @ViewBuilder private var meteorology: some View {
        let ranked = payload.ranked
        if !ranked.isEmpty {
            Card(
                language.text("Influence by variable", "各气象变量的影响"),
                subtitle: language.text(
                    "The spread (σ) of each contribution. Click a row to show or hide its panel below.",
                    "各分量贡献的标准差（σ）。点击某一行可在下方显示或隐藏它的分图。")
            ) {
                InfluenceRanking(
                    items: ranked, shown: $model.shownContributions, language: language)
            }
        }
        let total = payload.components.filter { $0.role == "total" }
        let picked = ranked.filter { model.shownContributions.contains($0.name) }
        let domain = ComponentSeries.domain(picked)
        Card(
            language.text("Contributions over time", "分量时间序列"),
            subtitle: language.text(
                "The variables' panels share one scale; the total has its own.",
                "各变量分图共用同一纵轴；总影响单独设轴。")
        ) {
            ForEach(total) { panel($0) }
            ForEach(picked) { panel($0, domain: domain) }
        }
    }

    private func panel(
        _ series: ComponentSeries, domain: ClosedRange<Double>? = nil
    ) -> some View {
        ComponentPanel(
            series: series, rows: payload.rows,
            domain: domain ?? ComponentSeries.domain([series]), language: language)
    }
}

/// What a decomposition column is called above its panel.
enum ComponentName {
    static func title(_ name: String, _ language: Language) -> String {
        switch name {
        case "date_unix": language.text("Trend", "长期趋势")
        case "day_julian": language.text("Annual cycle", "年周期")
        case "weekday": language.text("Weekly cycle", "周变化")
        case "hour": language.text("Diurnal cycle", "日变化")
        case "emi_noise": language.text("Short-term remainder", "短期残余")
        case "met_total": language.text("Total meteorological influence", "气象总影响")
        case "met_noise": language.text("Unexplained remainder", "未解释部分")
        default: name
        }
    }

    static func weekday(_ bin: Int, _ language: Language) -> String {
        let english = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        let chinese = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        guard english.indices.contains(bin) else { return "\(bin)" }
        return language.text(english[bin], chinese[bin])
    }

    static func number(_ value: Double) -> String {
        value.formatted(.number.precision(.significantDigits(1...3)))
    }
}

/// A panel's heading: what it shows, the column it comes from and one reading.
private struct ComponentHeading: View {
    let title: String
    let column: String
    let reading: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(title).font(.callout.weight(.semibold))
            if title != column {
                Text(column).font(.caption.monospaced()).foregroundStyle(Theme.mutedText)
            }
            Spacer(minLength: 0)
            Text(reading)
                .font(.caption.monospacedDigit())
                .foregroundStyle(Theme.mutedText)
                .lineLimit(1)
        }
    }
}

/// One component against the record. Zero is drawn, except under a level.
struct ComponentPanel: View {
    let series: ComponentSeries
    let rows: Int
    let domain: ClosedRange<Double>
    let language: Language

    /// The width of a y label, the same in every panel so their time axes line up.
    private static let labelWidth: CGFloat = 44

    private var color: Color {
        switch series.role {
        case "total": Theme.text.opacity(0.75)
        case "remainder": Theme.context
        default: Theme.series1
        }
    }

    private var column: String { series.level ? "emi_base + \(series.name)" : series.name }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ComponentHeading(
                title: ComponentName.title(series.name, language), column: column,
                reading: "σ \(ComponentName.number(series.sigma))")
            chart.frame(height: 100)
        }
        .padding(10)
        .well()
        .accessibilityElement(children: .combine)
        .accessibilityLabel(ComponentName.title(series.name, language))
    }

    private var chart: some View {
        Chart {
            if !series.level {
                RuleMark(y: .value("zero", 0))
                    .foregroundStyle(Theme.baseline)
                    .lineStyle(StrokeStyle(lineWidth: 1))
            }
            ForEach(series.points) { point in
                LineMark(x: .value("index", point.index), y: .value("value", point.value))
                    .foregroundStyle(color)
                    .lineStyle(StrokeStyle(lineWidth: 1.2, lineJoin: .round))
            }
        }
        .chartXScale(domain: 0...max(rows - 1, 1))
        .chartYScale(domain: domain)
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 6)) { mark in
                AxisTick(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.baseline)
                AxisValueLabel {
                    if let index = mark.as(Int.self), index < rows,
                        let point = series.nearest(to: Double(index)), !point.time.isEmpty
                    {
                        Text(String(point.time.prefix(10)))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(Theme.mutedText)
                    }
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) { mark in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.gridline)
                AxisValueLabel {
                    if let value = mark.as(Double.self) {
                        Text(ComponentName.number(value))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(Theme.mutedText)
                            .frame(width: Self.labelWidth, alignment: .trailing)
                    }
                }
            }
        }
        .chartOverlay { proxy in
            ComponentPointer(proxy: proxy, series: series, color: color)
        }
    }
}

/// The crosshair and its readout, kept apart so that moving the pointer does not
/// redraw the line.
private struct ComponentPointer: View {
    let proxy: ChartProxy
    let series: ComponentSeries
    let color: Color
    @State private var hovered: ComponentPoint?

    var body: some View {
        GeometryReader { geometry in
            if let anchor = proxy.plotFrame {
                let plot = geometry[anchor]
                Color.clear
                    .contentShape(Rectangle())
                    .onContinuousHover { phase in
                        guard case .active(let location) = phase, plot.contains(location),
                            let value: Double = proxy.value(atX: location.x - plot.minX)
                        else {
                            hovered = nil
                            return
                        }
                        hovered = series.nearest(to: value)
                    }
                if let point = hovered, let x = proxy.position(forX: point.index),
                    let y = proxy.position(forY: point.value)
                {
                    Rectangle()
                        .fill(Theme.crosshair)
                        .frame(width: 1, height: plot.height)
                        .position(x: plot.minX + x, y: plot.midY)
                        .allowsHitTesting(false)
                    Circle()
                        .fill(color)
                        .frame(width: 8, height: 8)
                        .overlay { Circle().strokeBorder(Theme.card, lineWidth: 2) }
                        .position(x: plot.minX + x, y: plot.minY + y)
                        .allowsHitTesting(false)
                    Text(point.readout)
                        .font(.caption.monospacedDigit())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(.regularMaterial, in: Capsule())
                        .overlay { Capsule().strokeBorder(Theme.hairline) }
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                        .padding(.trailing, 4)
                        .allowsHitTesting(false)
                }
            }
        }
    }
}

/// A component's mean through the day or the week, with the middle half of its
/// values as a wash.
struct CycleChart: View {
    let cycle: ComponentCycle
    let language: Language
    @State private var hovered: Int?

    private var weekly: Bool { cycle.name == "weekday" }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ComponentHeading(
                title: ComponentName.title(cycle.name, language), column: cycle.name,
                reading: readout)
            chart.frame(height: 130)
            Text(
                language.text(
                    "Mean and 25th–75th percentiles by \(weekly ? "day of week" : "hour of day")",
                    "按\(weekly ? "星期" : "小时")统计的均值与 25–75 百分位"))
                .font(.caption2)
                .foregroundStyle(Theme.mutedText)
        }
        .padding(10)
        .well()
        .accessibilityElement(children: .combine)
        .accessibilityLabel(ComponentName.title(cycle.name, language))
    }

    private func label(_ bin: Int) -> String {
        weekly ? ComponentName.weekday(bin, language) : String(format: "%02d:00", bin)
    }

    /// The bin under the pointer, else the spread.
    private var readout: String {
        if let bin = hovered, let index = cycle.bins.firstIndex(of: bin) {
            let n = ComponentName.number
            return "\(label(bin))  \(n(cycle.mean[index]))  [\(n(cycle.low[index])), \(n(cycle.high[index]))]"
        }
        return "σ \(ComponentName.number(cycle.sigma))"
    }

    private var chart: some View {
        Chart {
            RuleMark(y: .value("zero", 0))
                .foregroundStyle(Theme.baseline)
                .lineStyle(StrokeStyle(lineWidth: 1))
            ForEach(cycle.bins.indices, id: \.self) { index in
                AreaMark(
                    x: .value("bin", cycle.bins[index]),
                    yStart: .value("low", cycle.low[index]),
                    yEnd: .value("high", cycle.high[index])
                )
                .foregroundStyle(Theme.series1.opacity(0.14))
                LineMark(
                    x: .value("bin", cycle.bins[index]), y: .value("mean", cycle.mean[index])
                )
                .foregroundStyle(Theme.series1)
                .lineStyle(StrokeStyle(lineWidth: 2, lineJoin: .round))
            }
            if let bin = hovered, let index = cycle.bins.firstIndex(of: bin) {
                RuleMark(x: .value("bin", bin))
                    .foregroundStyle(Theme.crosshair)
                    .lineStyle(StrokeStyle(lineWidth: 1))
                PointMark(x: .value("bin", bin), y: .value("mean", cycle.mean[index]))
                    .foregroundStyle(Theme.series1)
                    .symbolSize(60)
            }
        }
        .chartXScale(domain: 0...(weekly ? 6 : 23))
        .chartXAxis {
            AxisMarks(values: weekly ? Array(0...6) : [0, 6, 12, 18, 23]) { mark in
                AxisTick(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(Theme.baseline)
                // The last label would otherwise be clipped at the plot's edge.
                AxisValueLabel(anchor: mark.index == mark.count - 1 ? .topTrailing : .top) {
                    if let bin = mark.as(Int.self) {
                        Text(label(bin))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(Theme.mutedText)
                    }
                }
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
                        hovered = cycle.nearestBin(to: value)
                    }
            }
        }
    }
}

/// Contributions ordered by spread, each a bar and a switch for its panel.
struct InfluenceRanking: View {
    let items: [ComponentSeries]
    @Binding var shown: Set<String>
    let language: Language

    var body: some View {
        let widest = items.map(\.sigma).max() ?? 0
        VStack(spacing: 2) {
            ForEach(items) { item in
                row(item, fraction: widest > 0 ? item.sigma / widest : 0)
            }
        }
    }

    private func row(_ item: ComponentSeries, fraction: Double) -> some View {
        let on = shown.contains(item.name)
        let remainder = item.role == "remainder"
        let title = ComponentName.title(item.name, language)
        return Button {
            if on { shown.remove(item.name) } else { shown.insert(item.name) }
        } label: {
            HStack(spacing: 10) {
                Image(systemName: on ? "checkmark.circle.fill" : "circle")
                    .imageScale(.small)
                    .foregroundStyle(on ? Theme.accent : Theme.mutedText)
                Text(title)
                    .font(remainder ? .callout : .callout.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(width: 170, alignment: .leading)
                ShareBar(fraction: fraction, color: remainder ? Theme.context : Theme.series1)
                    .accessibilityHidden(true)
                Text(ComponentName.number(item.sigma))
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
                    .frame(width: 56, alignment: .trailing)
            }
            .padding(.vertical, 3)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(item.name)
        .accessibilityLabel("\(title), σ \(ComponentName.number(item.sigma))")
        .accessibilityAddTraits(on ? [.isSelected] : [])
    }
}

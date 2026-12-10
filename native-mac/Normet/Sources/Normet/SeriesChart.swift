import AppKit
import Charts
import SwiftUI

struct ChartRow: Identifiable, Sendable, Equatable {
    var id: String { "\(series)#\(segment)#\(index)" }
    var seriesKey: String { "\(series)#\(segment)" }
    var series: String, segment: Int = 0, index: Int, value: Double
}

enum SeriesResolution: String, CaseIterable, Identifiable, Sendable {
    case raw, daily, weekly, monthly
    var id: String { rawValue }
    func title(_ L: Language) -> String {
        switch self {
        case .raw: L.text("Raw", "原始")
        case .daily: L.text("Daily", "日均")
        case .weekly: L.text("Weekly", "周均")
        case .monthly: L.text("Monthly", "月均")
        }
    }
}

/// View-free pointer lookup, resampling, and readout helpers for time-series charts.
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
                let label = name.hasSuffix("_normalised") ? "norm" : ChemicalFormula.format(name)
                parts.append("\(label): \(v.formatted(.number.precision(.significantDigits(1...4))))")
            }
        }
        return parts.joined(separator: "  ·  ")
    }

    static func supportsResolution(_ payload: SeriesPayload) -> Bool {
        guard payload.x.count >= 48, let first = payload.x.first, first.count >= 10 else { return false }
        let bytes = Array(first.utf8)
        return bytes[4] == UInt8(ascii: "-") && bytes[7] == UInt8(ascii: "-")
    }

    private static func bucketKey(for raw: String, resolution: SeriesResolution) -> String {
        let day = raw.count >= 10 ? String(raw.prefix(10)) : raw
        switch resolution {
        case .raw: return raw
        case .daily: return day
        case .monthly: return day.count >= 7 ? String(day.prefix(7)) : day
        case .weekly:
            guard day.count == 10,
                  let y = Int(day.prefix(4)),
                  let m = Int(day.dropFirst(5).prefix(2)),
                  let d = Int(day.dropFirst(8).prefix(2)) else { return day }
            var comps = DateComponents(); comps.year = y; comps.month = m; comps.day = d
            var cal = Calendar(identifier: .iso8601); cal.timeZone = TimeZone(secondsFromGMT: 0)!
            if let date = cal.date(from: comps) {
                let wy = cal.component(.yearForWeekOfYear, from: date)
                let wn = cal.component(.weekOfYear, from: date)
                return String(format: "%04d-W%02d", wy, wn)
            }
            return day
        }
    }

    static func aggregate(_ payload: SeriesPayload, names: [String], resolution: SeriesResolution) -> SeriesPayload {
        guard resolution != .raw, supportsResolution(payload) else { return payload }
        var order: [String] = []
        var bucketIdx: [String: Int] = [:]
        var sums: [String: [Double]] = [:]
        var counts: [String: [Int]] = [:]
        for n in names { sums[n] = []; counts[n] = [] }

        for i in 0..<payload.x.count {
            let key = bucketKey(for: payload.x[i], resolution: resolution)
            let b: Int
            if let existing = bucketIdx[key] {
                b = existing
            } else {
                b = order.count; bucketIdx[key] = b; order.append(key)
                for n in names { sums[n]!.append(0); counts[n]!.append(0) }
            }
            for n in names {
                if let col = payload.columns[n], col.indices.contains(i), let v = col[i], v.isFinite {
                    sums[n]![b] += v
                    counts[n]![b] += 1
                }
            }
        }
        guard order.count >= 2 else { return payload }
        var cols: [String: [Double?]] = [:]
        for n in names {
            let s = sums[n]!, c = counts[n]!
            cols[n] = zip(s, c).map { $1 > 0 ? ($0 / Double($1)) : nil }
        }
        return SeriesPayload(path: payload.path, rows: payload.rows, shown: order.count, x: order, columns: cols)
    }
}

extension SeriesPayload {
    func rows(_ names: [String], range: ClosedRange<Int>? = nil) -> [ChartRow] {
        names.flatMap { name -> [ChartRow] in
            let col = columns[name] ?? []
            let lo = max(0, range?.lowerBound ?? 0)
            let hi = min(col.count - 1, range?.upperBound ?? (col.count - 1))
            guard lo <= hi else { return [] }
            var out: [ChartRow] = []
            out.reserveCapacity(hi - lo + 1)
            var seg = 0
            var inGap = false
            for i in lo...hi {
                if let v = col[i], v.isFinite {
                    if inGap { seg += 1; inGap = false }
                    out.append(ChartRow(series: name, segment: seg, index: i, value: v))
                } else if !out.isEmpty {
                    inGap = true
                }
            }
            return out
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
        let palette = [Theme.series1, Theme.series2, Theme.series3, Theme.series4, Theme.series5, Theme.series6]
        var slot = 0, quiet = 0, styles: [String: SeriesStyle] = [:]
        for name in names {
            if context.contains(name) {
                styles[name] = SeriesStyle(color: Theme.context, width: 1.0, dash: quiet > 0 || dashed.contains(name) ? [3, 3] : [])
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
    var onPrintFigure: (() -> Void)? = nil

    @State private var resolution: SeriesResolution = .raw
    @State private var hiddenSeries: Set<String> = []
    @State private var zoomRange: ClosedRange<Int>?
    @State private var justCopied = false

    private var activePayload: SeriesPayload { SeriesChartLookup.aggregate(payload, names: names, resolution: resolution) }
    private var visibleNames: [String] {
        let vis = names.filter { !hiddenSeries.contains($0) }
        return vis.isEmpty ? names : vis
    }
    private var totalCount: Int { SeriesChartLookup.pointCount(activePayload, names: names) }
    private var clampedZoom: ClosedRange<Int>? {
        guard let z = zoomRange, totalCount > 2 else { return nil }
        let lo = max(0, min(z.lowerBound, totalCount - 2))
        let hi = max(lo + 1, min(z.upperBound, totalCount - 1))
        return (lo == 0 && hi == totalCount - 1) ? nil : (lo...hi)
    }
    private var domainRange: ClosedRange<Int> { clampedZoom ?? (0...max(totalCount - 1, 1)) }
    private var styles: [String: SeriesStyle] { SeriesStyle.resolve(names, context: context, dashed: dashed) }
    private var drawOrder: [String] { visibleNames.filter(context.contains) + visibleNames.filter { !context.contains($0) } }
    private var canAggregate: Bool { SeriesChartLookup.supportsResolution(payload) }

    var body: some View {
        let current = activePayload
        let styles = self.styles
        let domain = domainRange
        let zoomed = clampedZoom != nil
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 8) {
                if names.count > 1 {
                    Flow(spacing: 6) {
                        ForEach(names, id: \.self) { name in
                            let hidden = hiddenSeries.contains(name)
                            Button { toggleSeries(name) } label: {
                                HStack(spacing: 5) {
                                    LineSwatch(style: styles[name] ?? SeriesStyle(color: Theme.series1, width: 1.6, dash: []))
                                        .opacity(hidden ? 0.25 : 1)
                                    Text(ChemicalFormula.format(name)).font(.caption).foregroundStyle(hidden ? Theme.mutedText.opacity(0.5) : Theme.text)
                                }
                                .padding(.horizontal, 7).padding(.vertical, 3)
                                .background(hidden ? Color.clear : Theme.inset, in: Capsule())
                                .overlay { Capsule().strokeBorder(Theme.hairline, lineWidth: 0.75) }
                            }
                            .buttonStyle(.plain)
                            .help(hidden ? language.text("Show \(name)", "显示 \(name)") : language.text("Hide \(name)", "隐藏 \(name)"))
                        }
                    }
                }
                Spacer(minLength: 4)
                if canAggregate {
                    HStack(spacing: 2) {
                        ForEach(SeriesResolution.allCases) { res in
                            let active = resolution == res
                            Button {
                                resolution = res; zoomRange = nil
                            } label: {
                                Text(res.title(language))
                                    .font(.caption2.weight(active ? .semibold : .regular))
                                    .foregroundStyle(active ? Theme.text : Theme.mutedText)
                                    .padding(.horizontal, 6).padding(.vertical, 3)
                                    .background(active ? Theme.card : Color.clear, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                                    .overlay {
                                        if active { RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
                                    }
                            }.buttonStyle(.plain)
                        }
                    }
                    .padding(2)
                    .background(Theme.inset, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                }
                if zoomed {
                    HStack(spacing: 2) {
                        chartIconButton("chevron.left", language.text("Pan left", "向左平移")) { panZoom(by: -1) }
                        chartIconButton("chevron.right", language.text("Pan right", "向右平移")) { panZoom(by: 1) }
                        chartIconButton("minus.magnifyingglass", language.text("Zoom out", "缩小")) { zoomOutStep() }
                        Button { zoomRange = nil } label: {
                            Text(language.text("Reset", "重置")).font(.caption2.weight(.medium)).foregroundStyle(Theme.text)
                                .padding(.horizontal, 6).padding(.vertical, 3)
                        }.buttonStyle(.plain).help(language.text("Reset zoom (double-click chart)", "重置缩放（也可双击图表）"))
                    }
                    .padding(2)
                    .background(Theme.inset, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                    .overlay { RoundedRectangle(cornerRadius: 7, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
                }
                Button { copyChartSnapshot(current: current, styles: styles, domain: domain) } label: {
                    Image(systemName: justCopied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 10.5))
                        .foregroundStyle(justCopied ? Theme.good : Theme.mutedText)
                        .frame(width: 22, height: 22)
                        .background(Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
                }
                .buttonStyle(.plain)
                .help(language.text("Copy high-res white-paper chart image (3×)", "复制高清白底出版图表到剪贴板（3×）"))
                if let onPrintFigure {
                    Button(action: onPrintFigure) {
                        HStack(spacing: 4) {
                            Image(systemName: "printer").font(.system(size: 10, weight: .medium))
                            Text(language.text("Publication…", "出版图…")).font(.caption2.weight(.medium))
                        }
                        .foregroundStyle(Theme.text)
                        .padding(.horizontal, 7).padding(.vertical, 3.5)
                        .background(Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
                    }
                    .buttonStyle(.plain)
                    .help(language.text("Open publication figure studio (Elsevier / Nature / Copernicus / ACS) & export PDF/SVG/EPS/TIFF/PNG (⇧⌘P)",
                                        "打开期刊出版图排版预览与导出（Elsevier / Nature / Copernicus / ACS，支持 PDF/SVG/EPS/TIFF/PNG，⇧⌘P）"))
                }
            }

            chartCanvas(payload: current, styles: styles, domain: domain)
                .chartOverlay { proxy in
                    SeriesChartPointer(
                        proxy: proxy, payload: current, names: visibleNames, count: totalCount, styles: styles,
                        onZoom: { newRange in zoomRange = newRange },
                        onResetZoom: { zoomRange = nil }
                    )
                }
                .frame(minHeight: 280).accessibilityLabel(names.joined(separator: ", "))

            HStack(spacing: 8) {
                if let z = clampedZoom {
                    Text("\(SeriesChartLookup.xLabel(current, at: z.lowerBound)) → \(SeriesChartLookup.xLabel(current, at: z.upperBound))")
                        .font(.caption2.monospacedDigit()).foregroundStyle(Theme.text)
                    Text("·").foregroundStyle(.tertiary)
                    Text(language.text("Double-click to reset zoom", "双击图表恢复全览")).font(.caption2).foregroundStyle(Theme.mutedText)
                } else {
                    Text(language.text("Drag across chart to zoom · hover for values", "在图表上横向拖选放大 · 悬停查看数值"))
                        .font(.caption2).foregroundStyle(Theme.mutedText)
                }
                Spacer(minLength: 0)
            }
        }
        .onChange(of: payload.path) { _, _ in zoomRange = nil; hiddenSeries = [] }
    }

    private func chartCanvas(payload current: SeriesPayload, styles: [String: SeriesStyle], domain: ClosedRange<Int>) -> some View {
        Chart {
            ForEach(drawOrder, id: \.self) { name in
                ForEach(current.rows([name], range: domain)) { row in
                    LineMark(x: .value("index", row.index), y: .value("value", row.value), series: .value("series", row.seriesKey))
                        .foregroundStyle(styles[name]?.color ?? Theme.series1)
                        .lineStyle(StrokeStyle(lineWidth: styles[name]?.width ?? 1.4, lineJoin: .round, dash: styles[name]?.dash ?? []))
                        .interpolationMethod(.linear)
                }
            }
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 4)) { mark in
                AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.75)).foregroundStyle(Theme.plotBorder)
                AxisValueLabel {
                    if let idx = mark.as(Int.self), current.x.indices.contains(idx) {
                        Text(Self.compactTickLabel(current, at: idx))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(Theme.mutedText)
                            .lineLimit(1)
                            .fixedSize()
                    }
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.6)).foregroundStyle(Theme.gridline)
                AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.75)).foregroundStyle(Theme.plotBorder)
                AxisValueLabel().font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
            }
        }
        .publicationPlotFrame()
        .chartXScale(domain: domain).chartLegend(.hidden)
    }

    private static func compactTickLabel(_ payload: SeriesPayload, at idx: Int) -> String {
        let raw = SeriesChartLookup.xLabel(payload, at: idx)
        guard raw.count >= 10 else { return raw }
        let datePart = String(raw.prefix(10))
        if let first = payload.x.first, let last = payload.x.last,
           first.count >= 7, last.count >= 7 {
            let sameYear = first.prefix(4) == last.prefix(4)
            let sameMonth = first.prefix(7) == last.prefix(7)
            if sameMonth { return String(datePart.suffix(5)) } // MM-DD
            if sameYear { return String(datePart.prefix(7)) }  // YYYY-MM
            return String(datePart.prefix(7))                  // YYYY-MM
        }
        return datePart
    }

    private func chartIconButton(_ symbol: String, _ tip: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol).font(.system(size: 10, weight: .semibold)).foregroundStyle(Theme.mutedText)
                .frame(width: 20, height: 20).contentShape(Rectangle())
        }.buttonStyle(.plain).help(tip)
    }

    private func toggleSeries(_ name: String) {
        if hiddenSeries.contains(name) { hiddenSeries.remove(name) }
        else if visibleNames.count > 1 { hiddenSeries.insert(name) }
    }

    private func panZoom(by dir: Int) {
        guard let z = clampedZoom else { return }
        let span = z.upperBound - z.lowerBound
        let step = max(1, span / 3) * dir
        let lo = max(0, min(z.lowerBound + step, totalCount - 1 - span))
        zoomRange = lo...(lo + span)
    }

    private func zoomOutStep() {
        guard let z = clampedZoom else { return }
        let span = z.upperBound - z.lowerBound
        let expand = max(2, span / 2)
        let lo = max(0, z.lowerBound - expand), hi = min(totalCount - 1, z.upperBound + expand)
        zoomRange = (lo == 0 && hi == totalCount - 1) ? nil : (lo...hi)
    }

    private func copyChartSnapshot(current: SeriesPayload, styles: [String: SeriesStyle], domain: ClosedRange<Int>) {
        let renderView = VStack(alignment: .leading, spacing: 8) {
            if visibleNames.count > 1 {
                HStack(spacing: 14) {
                    ForEach(visibleNames, id: \.self) { name in
                        HStack(spacing: 5) {
                            LineSwatch(style: styles[name] ?? SeriesStyle(color: Theme.series1, width: 1.6, dash: []))
                            Text(ChemicalFormula.format(name)).font(.caption).foregroundStyle(Color(red: 0.11, green: 0.11, blue: 0.12))
                        }
                    }
                }
            }
            chartCanvas(payload: current, styles: styles, domain: domain).frame(width: 840, height: 340)
        }
        .padding(18)
        .background(Color.white)
        .environment(\.colorScheme, .light)
        let renderer = ImageRenderer(content: renderView)
        renderer.scale = 3.0
        if let nsImg = renderer.nsImage {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.writeObjects([nsImg])
            justCopied = true
            Task { try? await Task.sleep(for: .seconds(1.5)); justCopied = false }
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
    let onZoom: (ClosedRange<Int>) -> Void
    let onResetZoom: () -> Void
    @State private var hoverIndex: Int?
    @State private var dragStart: Int?
    @State private var dragCurrent: Int?

    var body: some View {
        GeometryReader { geo in
            if let anchor = proxy.plotFrame {
                let plot = geo[anchor]
                Color.clear.contentShape(Rectangle())
                    .onContinuousHover { phase in
                        if case .active(let loc) = phase, plot.contains(loc), let x: Double = proxy.value(atX: loc.x - plot.minX) {
                            hoverIndex = SeriesChartLookup.nearestIndex(to: x, count: count)
                        } else { hoverIndex = nil }
                    }
                    .gesture(
                        DragGesture(minimumDistance: 6)
                            .onChanged { value in
                                let sx = min(max(value.startLocation.x - plot.minX, 0), plot.width)
                                let cx = min(max(value.location.x - plot.minX, 0), plot.width)
                                if let a: Double = proxy.value(atX: sx), let b: Double = proxy.value(atX: cx) {
                                    dragStart = SeriesChartLookup.nearestIndex(to: a, count: count)
                                    dragCurrent = SeriesChartLookup.nearestIndex(to: b, count: count)
                                    hoverIndex = dragCurrent
                                }
                            }
                            .onEnded { _ in
                                if let a = dragStart, let b = dragCurrent {
                                    let lo = min(a, b), hi = max(a, b)
                                    if hi - lo >= 2 { onZoom(lo...hi) }
                                }
                                dragStart = nil; dragCurrent = nil
                            }
                    )
                    .onTapGesture(count: 2) { onResetZoom() }

                if let a = dragStart, let b = dragCurrent,
                   let x1 = proxy.position(forX: min(a, b)), let x2 = proxy.position(forX: max(a, b)) {
                    let left = plot.minX + min(x1, x2), width = max(2, abs(x2 - x1))
                    Rectangle().fill(Theme.accentWash)
                        .frame(width: width, height: plot.height)
                        .overlay(alignment: .leading) { Rectangle().fill(Theme.accent.opacity(0.6)).frame(width: 1) }
                        .overlay(alignment: .trailing) { Rectangle().fill(Theme.accent.opacity(0.6)).frame(width: 1) }
                        .position(x: left + width / 2, y: plot.midY)
                        .allowsHitTesting(false)
                    Text("\(SeriesChartLookup.xLabel(payload, at: min(a, b))) → \(SeriesChartLookup.xLabel(payload, at: max(a, b)))")
                        .font(.caption2.monospacedDigit()).padding(.horizontal, 9).padding(.vertical, 4)
                        .background(.regularMaterial, in: Capsule()).overlay { Capsule().strokeBorder(Theme.hairline) }
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading).padding(.top, 4).padding(.leading, 6)
                        .allowsHitTesting(false)
                }

                if dragStart == nil, let idx = hoverIndex, let xPos = proxy.position(forX: idx) {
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

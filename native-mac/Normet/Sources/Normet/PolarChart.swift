import SwiftUI

/// The polar binning drawn as a wind rose: each cell an annular sector, north up and
/// degrees clockwise (the meteorological convention the engine bins in), coloured on
/// a one-hue ramp, with the cell read out under the pointer.
struct WindRose: View {
    let payload: PolarPayload
    let language: Language
    let unit: String
    @State private var hovered: PolarCell?

    private var edges: [Double] { PolarGeometry.edges(payload) }
    private var range: ClosedRange<Double> { payload.meanRange ?? 0...1 }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            GeometryReader { geometry in
                let size = geometry.size
                Canvas { context, canvasSize in
                    draw(context, size: canvasSize)
                }
                .contentShape(Rectangle())
                .onContinuousHover { phase in
                    switch phase {
                    case let .active(point):
                        hovered = PolarGeometry.cell(at: point, in: size, payload: payload)
                    case .ended:
                        hovered = nil
                    }
                }
            }
            .frame(height: 290)
            .accessibilityElement()
            .accessibilityLabel(language.text("Wind rose of \(unit)", "\(unit) 风玫瑰图"))
            HStack(alignment: .center, spacing: 16) {
                legend
                Spacer(minLength: 0)
                Text(readout)
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(hovered == nil ? Color.secondary : Theme.text)
                    .lineLimit(1)
            }
        }
    }

    private var readout: String {
        guard let cell = hovered else {
            return language.text("Point at a cell to read it", "将指针移到格子上读数")
        }
        let mean = cell.mean.map { String(format: "%.4g", $0) } ?? "—"
        return language.text(
            "\(Int(cell.direction.rounded()))° · speed \(String(format: "%.2g", cell.speed)) · value \(mean) · n = \(cell.count)",
            "\(Int(cell.direction.rounded()))° · 风速 \(String(format: "%.2g", cell.speed)) · 数值 \(mean) · n = \(cell.count)")
    }

    private var legend: some View {
        HStack(spacing: 8) {
            Text(String(format: "%.3g", range.lowerBound)).monospacedDigit()
            LinearGradient(
                colors: stride(from: 0.0, through: 1.0, by: 0.125).map { Theme.ramp($0) },
                startPoint: .leading, endPoint: .trailing
            )
            .frame(width: 180, height: 10)
            .clipShape(Capsule())
            Text(String(format: "%.3g", range.upperBound)).monospacedDigit()
            Text(unit).foregroundStyle(.secondary)
        }
        .font(.caption)
    }

    private func draw(_ context: GraphicsContext, size: CGSize) {
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        let radius = PolarGeometry.radius(in: size)
        let top = edges.last ?? 1
        let span = range.upperBound - range.lowerBound
        let width = 360.0 / Double(max(payload.sectors, 1))

        for cell in payload.cells where cell.count > 0 {
            guard let mean = cell.mean, cell.band + 1 < edges.count else { continue }
            let inner = radius * edges[cell.band] / top
            let outer = radius * edges[cell.band + 1] / top
            // The canvas measures angles clockwise from east; the wind from north.
            let start = Angle.degrees(cell.direction - width / 2 - 90)
            let end = Angle.degrees(cell.direction + width / 2 - 90)
            var path = Path()
            path.addArc(
                center: center, radius: outer, startAngle: start, endAngle: end, clockwise: false)
            path.addArc(
                center: center, radius: inner, startAngle: end, endAngle: start, clockwise: true)
            path.closeSubpath()
            let fraction = span > 0 ? (mean - range.lowerBound) / span : 0.5
            context.fill(path, with: .color(Theme.ramp(fraction)))
            // A gap the colour of the card between neighbouring cells.
            context.stroke(path, with: .color(Theme.card), lineWidth: 1)
        }

        // Speed rings and their values, then the compass.
        for edge in edges.dropFirst() {
            let r = radius * edge / top
            let ring = Path(
                ellipseIn: CGRect(x: center.x - r, y: center.y - r, width: 2 * r, height: 2 * r))
            context.stroke(
                ring, with: .color(Theme.baseline),
                style: StrokeStyle(lineWidth: 0.6, dash: [2, 3]))
        }
        for edge in edges.dropFirst().enumerated().filter({ $0.offset % 2 == 1 || edges.count < 5 })
            .map(\.element)
        {
            let r = radius * edge / top
            let angle = Angle.degrees(-45).radians
            context.draw(
                Text(String(format: "%.2g", edge)).font(.caption2).foregroundStyle(Theme.mutedText),
                at: CGPoint(x: center.x + r * cos(angle) + 8, y: center.y + r * sin(angle) - 4))
        }
        let compass: [(String, Double)] = [("N", 0), ("E", 90), ("S", 180), ("W", 270)]
        let labels = ["N": "北", "E": "东", "S": "南", "W": "西"]
        for (letter, degrees) in compass {
            let angle = Angle.degrees(degrees - 90).radians
            let r = radius + 14
            context.draw(
                Text(language == .chinese ? labels[letter] ?? letter : letter)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Theme.mutedText),
                at: CGPoint(x: center.x + r * cos(angle), y: center.y + r * sin(angle)))
        }
    }
}

/// Where each cell sits, shared by the drawing and the pointer.
enum PolarGeometry {
    static func radius(in size: CGSize) -> Double {
        max(Double(min(size.width, size.height)) / 2 - 30, 10)
    }

    /// The speed bands' edges: the engine's, or equal steps where it sent none.
    static func edges(_ payload: PolarPayload) -> [Double] {
        if payload.speedEdges.count > 1, (payload.speedEdges.last ?? 0) > 0 {
            return payload.speedEdges
        }
        let bands = (payload.cells.map(\.band).max() ?? 0) + 1
        return (0...bands).map(Double.init)
    }

    static func cell(at point: CGPoint, in size: CGSize, payload: PolarPayload) -> PolarCell? {
        let dx = Double(point.x - size.width / 2)
        let dy = Double(point.y - size.height / 2)
        let radius = radius(in: size)
        let edges = edges(payload)
        guard let top = edges.last, top > 0 else { return nil }
        let speed = (dx * dx + dy * dy).squareRoot() / radius * top
        guard speed <= top,
            let band = edges.indices.dropLast().last(where: { speed >= edges[$0] })
        else { return nil }
        // Clockwise from north, as the engine bins.
        var degrees = atan2(dx, -dy) * 180 / .pi
        if degrees < 0 { degrees += 360 }
        let width = 360.0 / Double(max(payload.sectors, 1))
        return payload.cells.first { cell in
            guard cell.band == band, cell.count > 0 else { return false }
            let difference = abs((degrees - cell.direction + 540)
                .truncatingRemainder(dividingBy: 360) - 180)
            return difference <= width / 2
        }
    }
}


/// A stacked wind or pollution rose: the percent of rows from each direction
/// sector, each sector's bar cut into the values' classes -- the Qt Data tab's
/// two rose panels. North is up and degrees run clockwise, as the engine bins.
struct RoseChart: View {
    let rose: WindViewPayload.Rose
    let language: Language
    /// What the classes are: the wind speed for the wind rose, the value's own
    /// concentration for the pollution rose.
    let title: String
    let unit: String
    @State private var hovered: Cell?

    struct Cell: Equatable {
        var sector: Int
        var klass: Int
    }

    private var sectorWidth: Double { 360.0 / Double(max(rose.sectors, 1)) }

    /// The tallest sector's total, so every bar is on one percent scale.
    private var top: Double {
        max(rose.share.map { $0.reduce(0, +) }.max() ?? 0, 1e-9)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.callout.weight(.medium))
            GeometryReader { geometry in
                Canvas { context, size in
                    draw(context, size: size)
                }
                .contentShape(Rectangle())
                .onContinuousHover { phase in
                    switch phase {
                    case let .active(point):
                        hovered = cell(at: point, in: geometry.size)
                    case .ended:
                        hovered = nil
                    }
                }
            }
            .frame(height: 230)
            .accessibilityElement()
            .accessibilityLabel("\(title) rose")
            HStack(alignment: .center, spacing: 16) {
                legend
                Spacer(minLength: 0)
                Text(readout)
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(hovered == nil ? Color.secondary : Theme.text)
                    .lineLimit(1)
            }
        }
    }

    private var readout: String {
        guard let cell = hovered, rose.share.indices.contains(cell.sector),
            rose.share[cell.sector].indices.contains(cell.klass)
        else {
            return language.text("Point at a sector to read it", "将指针移到扇区上读数")
        }
        let percent = String(format: "%.1f", rose.share[cell.sector][cell.klass])
        let heading = String(format: "%.0f", Double(cell.sector) * sectorWidth)
        return "\(heading)° · \(classLabel(cell.klass)) · \(percent) %"
    }

    private var legend: some View {
        HStack(spacing: 10) {
            ForEach(0..<classes, id: \.self) { klass in
                HStack(spacing: 4) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(classColor(klass))
                        .frame(width: 10, height: 10)
                    Text(classLabel(klass)).monospacedDigit()
                }
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
    }

    private var classes: Int { rose.edges.count }

    /// Each class one step of the sequential ramp, low to high.
    private func classColor(_ klass: Int) -> Color {
        Theme.ramp(classes > 1 ? (Double(klass) + 0.5) / Double(classes) : 0.5)
    }

    private func classLabel(_ klass: Int) -> String {
        guard rose.edges.indices.contains(klass) else { return "--" }
        let low = String(format: "%g", rose.edges[klass])
        let suffix = unit.isEmpty ? "" : " \(unit)"
        if rose.edges.indices.contains(klass + 1) {
            return "\(low)–\(String(format: "%g", rose.edges[klass + 1]))\(suffix)"
        }
        return language.text("≥ \(low)\(suffix)", "≥ \(low)\(suffix)")
    }

    private func draw(_ context: GraphicsContext, size: CGSize) {
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        let radius = PolarGeometry.radius(in: size)
        let width = sectorWidth
        let scale = top
        for sector in rose.share.indices where rose.share[sector].reduce(0, +) > 0 {
            let centre = Double(sector) * width
            var cumulative = 0.0
            for klass in rose.share[sector].indices {
                let value = rose.share[sector][klass]
                defer { cumulative += value }
                guard value > 0 else { continue }
                let inner = radius * cumulative / scale
                let outer = radius * (cumulative + value) / scale
                // The canvas measures angles clockwise from east; the wind from north.
                let start = Angle.degrees(centre - width / 2 - 90)
                let end = Angle.degrees(centre + width / 2 - 90)
                var path = Path()
                path.addArc(
                    center: center, radius: outer, startAngle: start, endAngle: end,
                    clockwise: false)
                path.addArc(
                    center: center, radius: inner, startAngle: end, endAngle: start,
                    clockwise: true)
                path.closeSubpath()
                context.fill(path, with: .color(classColor(klass)))
                context.stroke(path, with: .color(Theme.card), lineWidth: 1)
            }
        }
        // The percent rings: four steps of the tallest sector.
        for step in 1...4 {
            let fraction = Double(step) / 4
            let r = radius * fraction
            let ring = Path(
                ellipseIn: CGRect(x: center.x - r, y: center.y - r, width: 2 * r, height: 2 * r))
            context.stroke(
                ring, with: .color(Theme.baseline),
                style: StrokeStyle(lineWidth: 0.6, dash: [2, 3]))
            let angle = Angle.degrees(-45).radians
            context.draw(
                Text(String(format: "%.0f%%", scale * fraction)).font(.caption2)
                    .foregroundStyle(Theme.mutedText),
                at: CGPoint(x: center.x + r * cos(angle) + 8, y: center.y + r * sin(angle) - 4))
        }
        let compass: [(String, Double)] = [("N", 0), ("E", 90), ("S", 180), ("W", 270)]
        let labels = ["N": "北", "E": "东", "S": "南", "W": "西"]
        for (letter, degrees) in compass {
            let angle = Angle.degrees(degrees - 90).radians
            let r = radius + 14
            context.draw(
                Text(language == .chinese ? labels[letter] ?? letter : letter)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(Theme.mutedText),
                at: CGPoint(x: center.x + r * cos(angle), y: center.y + r * sin(angle)))
        }
    }

    /// The sector and class under the pointer, for the readout.
    private func cell(at point: CGPoint, in size: CGSize) -> Cell? {
        let dx = Double(point.x - size.width / 2)
        let dy = Double(point.y - size.height / 2)
        let radius = PolarGeometry.radius(in: size)
        let distance = (dx * dx + dy * dy).squareRoot()
        guard distance <= radius else { return nil }
        var degrees = atan2(dx, -dy) * 180 / .pi
        if degrees < 0 { degrees += 360 }
        let width = sectorWidth
        let sector = Int((degrees + width / 2) / width) % max(rose.sectors, 1)
        guard rose.share.indices.contains(sector) else { return nil }
        let percent = distance / radius * top
        var cumulative = 0.0
        for klass in rose.share[sector].indices {
            cumulative += rose.share[sector][klass]
            if percent <= cumulative { return Cell(sector: sector, klass: klass) }
        }
        return Cell(sector: sector, klass: max(rose.share[sector].count - 1, 0))
    }
}

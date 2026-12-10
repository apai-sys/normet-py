import SwiftUI

struct WindRose: View {
    let payload: PolarPayload, language: Language, unit: String
    @State private var hovered: PolarCell?

    private var edges: [Double] { PolarGeometry.edges(payload) }
    private var range: ClosedRange<Double> { payload.meanRange ?? 0...1 }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            GeometryReader { geo in
                Canvas { draw($0, size: $1) }
                    .contentShape(Rectangle())
                    .onContinuousHover { hovered = ($0.activePoint).flatMap { PolarGeometry.cell(at: $0, in: geo.size, payload: payload) } }
            }
            .frame(height: 290).accessibilityElement()
            .accessibilityLabel(language.text("Wind rose of \(unit)", "\(unit) 风玫瑰图"))
            HStack(alignment: .center, spacing: 16) {
                HStack(spacing: 8) {
                    Text(String(format: "%.3g", range.lowerBound)).monospacedDigit()
                    LinearGradient(colors: stride(from: 0.0, through: 1.0, by: 0.125).map(Theme.ramp), startPoint: .leading, endPoint: .trailing)
                        .frame(width: 180, height: 10).clipShape(Capsule())
                    Text(String(format: "%.3g", range.upperBound)).monospacedDigit()
                    Text(ChemicalFormula.format(unit)).foregroundStyle(.secondary)
                }.font(.caption)
                Spacer(minLength: 0)
                Text(readout).font(.callout.monospacedDigit()).foregroundStyle(hovered == nil ? Color.secondary : Theme.text).lineLimit(1)
            }
        }
    }

    private var readout: String {
        guard let c = hovered else { return language.text("Point at a cell to read it", "将指针移到格子上读数") }
        let mean = c.mean.map { String(format: "%.4g", $0) } ?? "—"
        return language.text("\(Int(c.direction.rounded()))° · speed \(String(format: "%.2g", c.speed)) · value \(mean) · n = \(c.count)",
                             "\(Int(c.direction.rounded()))° · 风速 \(String(format: "%.2g", c.speed)) · 数值 \(mean) · n = \(c.count)")
    }

    private func draw(_ ctx: GraphicsContext, size: CGSize) {
        let center = CGPoint(x: size.width / 2, y: size.height / 2), radius = PolarGeometry.radius(in: size)
        let top = edges.last ?? 1, span = range.upperBound - range.lowerBound, width = 360.0 / Double(max(payload.sectors, 1))
        for cell in payload.cells where cell.count > 0 {
            guard let mean = cell.mean, cell.band + 1 < edges.count else { continue }
            let path = PolarGeometry.sectorPath(center: center, inner: radius * edges[cell.band] / top,
                                                outer: radius * edges[cell.band + 1] / top, direction: cell.direction, width: width)
            ctx.fill(path, with: .color(Theme.ramp(span > 0 ? (mean - range.lowerBound) / span : 0.5)))
            ctx.stroke(path, with: .color(Theme.card), lineWidth: 1)
        }
        let rings = edges.dropFirst().enumerated().map { idx, edge in
            (r: radius * edge / top, label: (idx % 2 == 1 || edges.count < 5) ? String(format: "%.2g", edge) : nil)
        }
        PolarGeometry.drawRingsAndCompass(ctx, center: center, radius: radius, rings: rings, language: language)
    }
}

private extension HoverPhase {
    var activePoint: CGPoint? { if case .active(let p) = self { return p }; return nil }
}

/// Shared geometry, drawing, and hit-testing for polar/rose charts.
enum PolarGeometry {
    static func radius(in size: CGSize) -> Double { max(Double(min(size.width, size.height)) / 2 - 30, 10) }

    static func edges(_ payload: PolarPayload) -> [Double] {
        if payload.speedEdges.count > 1, (payload.speedEdges.last ?? 0) > 0 { return payload.speedEdges }
        return (0...((payload.cells.map(\.band).max() ?? 0) + 1)).map(Double.init)
    }

    static func polarCoords(at point: CGPoint, in size: CGSize) -> (distance: Double, degrees: Double) {
        let dx = Double(point.x - size.width / 2), dy = Double(point.y - size.height / 2)
        var deg = atan2(dx, -dy) * 180 / .pi
        if deg < 0 { deg += 360 }
        return ((dx * dx + dy * dy).squareRoot(), deg)
    }

    static func cell(at point: CGPoint, in size: CGSize, payload: PolarPayload) -> PolarCell? {
        let (dist, degrees) = polarCoords(at: point, in: size), radius = radius(in: size), edges = edges(payload)
        guard let top = edges.last, top > 0 else { return nil }
        let speed = dist / radius * top
        guard speed <= top, let band = edges.indices.dropLast().last(where: { speed >= edges[$0] }) else { return nil }
        let width = 360.0 / Double(max(payload.sectors, 1))
        return payload.cells.first { cell in
            cell.band == band && cell.count > 0 && abs((degrees - cell.direction + 540).truncatingRemainder(dividingBy: 360) - 180) <= width / 2
        }
    }

    static func sectorPath(center: CGPoint, inner: Double, outer: Double, direction: Double, width: Double) -> Path {
        let start = Angle.degrees(direction - width / 2 - 90), end = Angle.degrees(direction + width / 2 - 90)
        var path = Path()
        path.addArc(center: center, radius: outer, startAngle: start, endAngle: end, clockwise: false)
        path.addArc(center: center, radius: inner, startAngle: end, endAngle: start, clockwise: true)
        path.closeSubpath()
        return path
    }

    static func drawRingsAndCompass(_ ctx: GraphicsContext, center: CGPoint, radius: Double,
                                    rings: [(r: Double, label: String?)], language: Language) {
        let labelAngle = Angle.degrees(-45).radians
        for (idx, ring) in rings.enumerated() {
            let ellipse = Path(ellipseIn: CGRect(x: center.x - ring.r, y: center.y - ring.r, width: 2 * ring.r, height: 2 * ring.r))
            let isOuter = idx == rings.count - 1
            ctx.stroke(ellipse, with: .color(isOuter ? Theme.plotBorder : Theme.baseline),
                       style: isOuter ? StrokeStyle(lineWidth: 0.75) : StrokeStyle(lineWidth: 0.6, dash: [2, 3]))
            if let text = ring.label {
                ctx.draw(Text(text).font(.caption2).foregroundStyle(Theme.mutedText),
                         at: CGPoint(x: center.x + ring.r * cos(labelAngle) + 8, y: center.y + ring.r * sin(labelAngle) - 4))
            }
        }
        let compass: [(String, String, Double)] = [("N", "北", 0), ("E", "东", 90), ("S", "南", 180), ("W", "西", 270)]
        for (en, zh, deg) in compass {
            let a = Angle.degrees(deg - 90).radians, r = radius + 14
            ctx.draw(Text(language.text(en, zh)).font(.callout.weight(.semibold)).foregroundStyle(Theme.mutedText),
                     at: CGPoint(x: center.x + r * cos(a), y: center.y + r * sin(a)))
        }
    }
}

struct RoseChart: View {
    let rose: WindViewPayload.Rose, language: Language, title: String, unit: String
    @State private var hovered: Cell?

    struct Cell: Equatable { var sector, klass: Int }

    private var sectorWidth: Double { 360.0 / Double(max(rose.sectors, 1)) }
    private var top: Double { max(rose.share.map { $0.reduce(0, +) }.max() ?? 0, 1e-9) }
    private var classes: Int { rose.edges.count }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.callout.weight(.medium))
            GeometryReader { geo in
                Canvas { draw($0, size: $1) }
                    .contentShape(Rectangle())
                    .onContinuousHover { hovered = ($0.activePoint).flatMap { cell(at: $0, in: geo.size) } }
            }.frame(height: 230).accessibilityElement().accessibilityLabel("\(title) rose")
            HStack(alignment: .center, spacing: 16) {
                HStack(spacing: 10) {
                    ForEach(0..<classes, id: \.self) { k in
                        HStack(spacing: 4) {
                            RoundedRectangle(cornerRadius: 2).fill(classColor(k)).frame(width: 10, height: 10)
                            Text(classLabel(k)).monospacedDigit()
                        }
                    }
                }.font(.caption).foregroundStyle(.secondary)
                Spacer(minLength: 0)
                Text(readout).font(.callout.monospacedDigit()).foregroundStyle(hovered == nil ? Color.secondary : Theme.text).lineLimit(1)
            }
        }
    }

    private var readout: String {
        guard let c = hovered, rose.share.indices.contains(c.sector), rose.share[c.sector].indices.contains(c.klass)
        else { return language.text("Point at a sector to read it", "将指针移到扇区上读数") }
        return "\(String(format: "%.0f", Double(c.sector) * sectorWidth))° · \(classLabel(c.klass)) · \(String(format: "%.1f", rose.share[c.sector][c.klass])) %"
    }

    private func classColor(_ klass: Int) -> Color { Theme.ramp(classes > 1 ? (Double(klass) + 0.5) / Double(classes) : 0.5) }
    private func classLabel(_ klass: Int) -> String {
        guard rose.edges.indices.contains(klass) else { return "--" }
        let formattedUnit = ChemicalFormula.format(unit)
        let low = String(format: "%g", rose.edges[klass]), suf = formattedUnit.isEmpty ? "" : " \(formattedUnit)"
        return rose.edges.indices.contains(klass + 1) ? "\(low)–\(String(format: "%g", rose.edges[klass + 1]))\(suf)" : "≥ \(low)\(suf)"
    }

    private func draw(_ ctx: GraphicsContext, size: CGSize) {
        let center = CGPoint(x: size.width / 2, y: size.height / 2), radius = PolarGeometry.radius(in: size)
        let width = sectorWidth, scale = top
        for sector in rose.share.indices where rose.share[sector].reduce(0, +) > 0 {
            var cumulative = 0.0
            for klass in rose.share[sector].indices {
                let value = rose.share[sector][klass]; defer { cumulative += value }
                guard value > 0 else { continue }
                let path = PolarGeometry.sectorPath(center: center, inner: radius * cumulative / scale,
                                                    outer: radius * (cumulative + value) / scale,
                                                    direction: Double(sector) * width, width: width)
                ctx.fill(path, with: .color(classColor(klass))); ctx.stroke(path, with: .color(Theme.card), lineWidth: 1)
            }
        }
        let rings = (1...4).map { step -> (r: Double, label: String?) in
            let f = Double(step) / 4; return (radius * f, String(format: "%.0f%%", scale * f))
        }
        PolarGeometry.drawRingsAndCompass(ctx, center: center, radius: radius, rings: rings, language: language)
    }

    private func cell(at point: CGPoint, in size: CGSize) -> Cell? {
        let (dist, degrees) = PolarGeometry.polarCoords(at: point, in: size), radius = PolarGeometry.radius(in: size)
        guard dist <= radius else { return nil }
        let sector = Int((degrees + sectorWidth / 2) / sectorWidth) % max(rose.sectors, 1)
        guard rose.share.indices.contains(sector) else { return nil }
        let percent = dist / radius * top
        var cumulative = 0.0
        for klass in rose.share[sector].indices {
            cumulative += rose.share[sector][klass]
            if percent <= cumulative { return Cell(sector: sector, klass: klass) }
        }
        return Cell(sector: sector, klass: max(rose.share[sector].count - 1, 0))
    }
}

import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Pages & Workbench Split

enum WorkbenchDensity: Sendable { case regular, rail }

private struct WorkbenchDensityKey: EnvironmentKey {
    static let defaultValue: WorkbenchDensity = .regular
}

extension EnvironmentValues {
    var workbenchDensity: WorkbenchDensity {
        get { self[WorkbenchDensityKey.self] }
        set { self[WorkbenchDensityKey.self] = newValue }
    }
}

struct Page<Content: View>: View {
    @ViewBuilder var content: () -> Content
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.gap) { content() }
                .padding(Theme.pagePadding).frame(maxWidth: Theme.pageWidth, alignment: .leading).frame(maxWidth: .infinity)
        }.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }
}

struct FixedPage<Content: View>: View {
    @ViewBuilder var content: () -> Content
    var body: some View {
        VStack(alignment: .leading, spacing: Theme.gap) { content() }
            .padding(Theme.pagePadding).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

/// Adaptive side-by-side scientific workbench: collapsible resizable parameter rail on the left,
/// full-bleed results & interactive plots canvas on the right (stacks cleanly when narrow).
struct WorkbenchSplit<Controls: View, Results: View>: View {
    @Bindable var model: AppModel
    var minSplitWidth: CGFloat = 600
    @ViewBuilder var controls: () -> Controls
    @ViewBuilder var results: () -> Results
    @State private var dragStartWidth: CGFloat?
    @State private var hoveringDivider = false

    var body: some View {
        GeometryReader { geo in
            if geo.size.width >= minSplitWidth {
                HStack(spacing: 0) {
                    if model.showControlsRail {
                        let minRail: CGFloat = 256
                        let maxRail = max(minRail, min(420, geo.size.width * 0.43))
                        let railW = min(max(model.controlsRailWidth, minRail), maxRail)
                        ScrollView {
                            VStack(alignment: .leading, spacing: 10) { controls() }
                                .frame(width: max(180, railW - 20), alignment: .leading)
                                .padding(10)
                        }
                        .environment(\.workbenchDensity, .rail)
                        .frame(width: railW, alignment: .leading)
                        .frame(maxHeight: .infinity, alignment: .top)
                        .background(Theme.sidebar.opacity(0.6))
                        .clipped()

                        splitDivider(minRail: minRail, maxRail: maxRail)
                    }
                    ScrollView {
                        VStack(alignment: .leading, spacing: Theme.gap) { results() }
                            .padding(Theme.pagePadding)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                }
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: Theme.gap) {
                        if model.showControlsRail { controls() }
                        results()
                    }
                    .padding(Theme.pagePadding)
                    .frame(maxWidth: Theme.pageWidth, alignment: .leading)
                    .frame(maxWidth: .infinity)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func splitDivider(minRail: CGFloat, maxRail: CGFloat) -> some View {
        ZStack {
            Rectangle().fill(hoveringDivider ? Theme.accent.opacity(0.45) : Theme.hairline)
                .frame(width: hoveringDivider ? 2 : 1)
        }
        .frame(width: 7)
        .frame(maxHeight: .infinity)
        .contentShape(Rectangle())
        .onHover { over in
            hoveringDivider = over
            if over { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() }
        }
        .gesture(
            DragGesture(minimumDistance: 1, coordinateSpace: .global)
                .onChanged { value in
                    if dragStartWidth == nil { dragStartWidth = model.controlsRailWidth }
                    let proposed = (dragStartWidth ?? 308) + value.translation.width
                    model.controlsRailWidth = min(max(proposed, minRail), maxRail)
                }
                .onEnded { _ in dragStartWidth = nil }
        )
        .onTapGesture(count: 2) { model.controlsRailWidth = 308 }
        .help(model.language.text("Drag to resize parameter rail · double-click to reset", "拖动调整参数栏宽度 · 双击复位"))
    }
}

/// Apple Sequoia underline sub-tab bar (mirrors Qt's `#pageTabBar` for instant result view switching).
struct SubTabBar: View {
    struct Item: Identifiable {
        let id: String
        let title: String
        var symbol: String? = nil
        var badge: String? = nil
        var dot: Color? = nil
    }
    let items: [Item]
    @Binding var selection: String

    var body: some View {
        VStack(spacing: 0) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 2) {
                    ForEach(items) { item in
                        let active = selection == item.id
                        Button { selection = item.id } label: {
                            VStack(spacing: 5) {
                                HStack(spacing: 4) {
                                    if let sym = item.symbol {
                                        Image(systemName: sym).font(.system(size: 10.5, weight: active ? .semibold : .regular))
                                    }
                                    Text(item.title).font(.caption.weight(active ? .semibold : .medium)).lineLimit(1)
                                    if let dot = item.dot { Circle().fill(dot).frame(width: 6, height: 6) }
                                    if let badge = item.badge, !badge.isEmpty {
                                        Text(badge).font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
                                            .padding(.horizontal, 5).padding(.vertical, 1)
                                            .background(Theme.inset, in: Capsule())
                                    }
                                }
                                .foregroundStyle(active ? Theme.text : Theme.mutedText)
                                .padding(.horizontal, 6).padding(.top, 4)
                                Rectangle().fill(active ? Theme.accent : Color.clear).frame(height: 2)
                                    .clipShape(Capsule())
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityAddTraits(active ? .isSelected : [])
                    }
                }
            }
            Rule()
        }
    }
}

// MARK: - Surfaces & Primary Button (Apple Sequoia)

private struct Surface: ViewModifier {
    let radius: CGFloat, clipped: Bool
    @Environment(\.colorScheme) private var scheme
    private var shape: RoundedRectangle { RoundedRectangle(cornerRadius: radius, style: .continuous) }

    @ViewBuilder func body(content: Content) -> some View {
        if clipped { ground(content.clipShape(shape)) } else { ground(content) }
    }
    private func ground(_ content: some View) -> some View {
        content
            .background { shape.fill(Theme.card).shadow(color: .black.opacity(scheme == .dark ? 0 : 0.045), radius: 3, y: 1) }
            .overlay { shape.strokeBorder(Theme.hairline, lineWidth: scheme == .dark ? 0.9 : 0.75).allowsHitTesting(false) }
    }
}

extension View {
    func surface(radius: CGFloat = Theme.cardRadius, clipped: Bool = false) -> some View { modifier(Surface(radius: radius, clipped: clipped)) }
    func prominent() -> some View { buttonStyle(NativePrimaryButtonStyle()) }
    func nativePrimaryAction() -> some View { buttonStyle(NativePrimaryButtonStyle()) }

    func well(radius: CGFloat = Theme.controlRadius) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return background(Theme.inset, in: shape).overlay { shape.strokeBorder(Theme.hairline).allowsHitTesting(false) }
    }

    /// Crisp 4-side journal-style frame around a Swift Charts plot area (matching cume / matplotlib spines).
    func publicationPlotFrame() -> some View {
        chartPlotStyle { plot in
            plot.border(Theme.plotBorder, width: 0.75)
        }
    }

    func standardChartAxes(xCount: Int = 6, yCount: Int = 4, showXGrid: Bool = false) -> some View {
        chartXAxis {
            AxisMarks(values: .automatic(desiredCount: xCount)) { _ in
                if showXGrid { AxisGridLine(stroke: StrokeStyle(lineWidth: 0.6)).foregroundStyle(Theme.gridline) }
                AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.75)).foregroundStyle(Theme.plotBorder)
                AxisValueLabel().font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: yCount)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 0.6)).foregroundStyle(Theme.gridline)
                AxisTick(length: 4, stroke: StrokeStyle(lineWidth: 0.75)).foregroundStyle(Theme.plotBorder)
                AxisValueLabel().font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
            }
        }
        .publicationPlotFrame()
    }
}

private struct NativePrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlSize) private var controlSize

    func makeBody(configuration: Configuration) -> some View {
        let vPad: CGFloat = switch controlSize { case .mini: 3; case .small: 5; case .large: 9; default: 6 }
        let hPad: CGFloat = switch controlSize { case .mini: 8; case .small: 10; case .large: 16; default: 12 }
        let shape = RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
        configuration.label
            .font(controlSize == .small || controlSize == .mini ? .callout.weight(.semibold) : .body.weight(.semibold))
            .foregroundStyle(isEnabled ? Theme.onAction : Theme.mutedText)
            .padding(.horizontal, hPad).padding(.vertical, vPad)
            .background(shape.fill(isEnabled ? Theme.accentFill : Theme.inset))
            .overlay { if !isEnabled { shape.strokeBorder(Theme.hairline) } }
            .opacity(configuration.isPressed ? 0.84 : 1)
    }
}

struct Rule: View { var body: some View { Rectangle().fill(Theme.hairline).frame(height: 1).accessibilityHidden(true) } }

struct Card<Accessory: View, Content: View>: View {
    @Environment(\.workbenchDensity) private var density
    private let title, subtitle: String?; private let accessory: Accessory; private let content: Content
    init(_ title: String? = nil, subtitle: String? = nil, @ViewBuilder content: () -> Content, @ViewBuilder accessory: () -> Accessory) {
        self.title = title; self.subtitle = subtitle; self.content = content(); self.accessory = accessory()
    }
    var body: some View {
        VStack(alignment: .leading, spacing: density == .rail ? 10 : 12) {
            if let title { CardHeader(title, subtitle: subtitle) { accessory } }
            content
        }.padding(density == .rail ? 12 : 16).frame(maxWidth: .infinity, alignment: .leading).surface()
    }
}
extension Card where Accessory == EmptyView {
    init(_ title: String? = nil, subtitle: String? = nil, @ViewBuilder content: () -> Content) { self.init(title, subtitle: subtitle, content: content) { EmptyView() } }
}

struct CardHeader<Accessory: View>: View {
    private let title: String; private let subtitle: String?; private let accessory: Accessory
    init(_ title: String, subtitle: String? = nil, @ViewBuilder accessory: () -> Accessory) { self.title = title; self.subtitle = subtitle; self.accessory = accessory() }
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.headline).accessibilityAddTraits(.isHeader)
                if let subtitle, !subtitle.isEmpty { Text(subtitle).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
            }
            Spacer(minLength: 0); accessory
        }
    }
}
extension CardHeader where Accessory == EmptyView {
    init(_ title: String, subtitle: String? = nil) { self.init(title, subtitle: subtitle) { EmptyView() } }
}

struct PanelBar<Content: View>: View {
    @ViewBuilder var content: () -> Content
    var body: some View { HStack(spacing: 12) { content() }.frame(maxWidth: .infinity, minHeight: 28, alignment: .leading) }
}

// MARK: - Forms & Shared Panel Helpers

struct FormRow<Control: View>: View {
    @Environment(\.workbenchDensity) private var density
    private let label, help: String; private let control: Control
    init(_ label: String, help: String = "", @ViewBuilder control: () -> Control) { self.label = label; self.help = help; self.control = control() }
    var body: some View {
        if density == .rail {
            VStack(alignment: .leading, spacing: 5) {
                Text(label).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                control
                if !help.isEmpty { Text(help).font(.caption2).foregroundStyle(Theme.mutedText).fixedSize(horizontal: false, vertical: true) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(label).foregroundStyle(.secondary).frame(width: Theme.labelWidth, alignment: .leading)
                VStack(alignment: .leading, spacing: 4) {
                    control
                    if !help.isEmpty { Text(help).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
                }
                Spacer(minLength: 0)
            }.frame(minHeight: 28)
        }
    }
}

struct Segments<Value: Hashable>: View {
    @Environment(\.workbenchDensity) private var density
    let label: String; @Binding var selection: Value; let options: [(value: Value, title: String)]

    private var wrapsInRail: Bool {
        guard density == .rail else { return false }
        let chars = options.reduce(0) { $0 + $1.title.count }
        return options.count >= 3 || chars > 12
    }

    var body: some View {
        if wrapsInRail {
            Flow(spacing: 5) {
                ForEach(options, id: \.value) { opt in
                    let active = selection == opt.value
                    Button { selection = opt.value } label: {
                        Text(opt.title)
                            .font(.caption.weight(active ? .semibold : .regular))
                            .foregroundStyle(active ? Theme.onAction : Theme.text)
                            .padding(.horizontal, 9).padding(.vertical, 4.5)
                            .background(active ? Theme.accentFill : Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                            .overlay {
                                if !active {
                                    RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75)
                                }
                            }
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(active ? .isSelected : [])
                }
            }
        } else {
            Picker(label, selection: $selection) { ForEach(options, id: \.value) { Text($0.title).tag($0.value) } }
                .pickerStyle(.segmented).labelsHidden().fixedSize()
        }
    }
}

struct SegmentRow<Value: Hashable>: View {
    let label: String; var help = ""; @Binding var selection: Value; let options: [(value: Value, title: String)]
    var body: some View { FormRow(label, help: help) { Segments(label: label, selection: $selection, options: options) } }
}

struct TextRow: View {
    let label: String; var placeholder = ""; @Binding var text: String; var help = ""; var mono = false; var width: CGFloat = 240
    var body: some View {
        FormRow(label, help: help) {
            TextField(placeholder.isEmpty ? label : placeholder, text: $text)
                .textFieldStyle(.roundedBorder).font(mono ? .callout.monospaced() : .body).frame(maxWidth: width)
        }
    }
}

struct StepperRow: View {
    let label: String; @Binding var value: Int; var range: ClosedRange<Int>; var step = 1; var unit = ""; var help = ""
    var body: some View {
        FormRow(label, help: help) {
            HStack(spacing: 8) { NumberStepper(label: label, value: $value, range: range, step: step); if !unit.isEmpty { Caption(unit) } }
        }
    }
}

struct DecimalRow: View {
    let label: String; @Binding var value: Double; var unit = ""; var help = ""
    var body: some View {
        FormRow(label, help: help) { HStack(spacing: 8) { DecimalField(label: label, value: $value); if !unit.isEmpty { Caption(unit) } } }
    }
}

struct MenuRow<Value: Hashable>: View {
    @Environment(\.workbenchDensity) private var density
    let label: String; var help = ""; @Binding var selection: Value; let options: [(value: Value, title: String)]; var width: CGFloat? = 240
    var body: some View {
        FormRow(label, help: help) {
            Picker(label, selection: $selection) { ForEach(options, id: \.value) { Text($0.title).tag($0.value) } }
                .pickerStyle(.menu).labelsHidden()
                .frame(maxWidth: density == .rail ? .infinity : width, alignment: .leading)
        }
    }
}

struct ColumnMenuRow: View {
    @Environment(\.workbenchDensity) private var density
    let label: String; var help = ""; @Binding var selection: String; let columns: [String]; var noneTitle: String? = nil; var width: CGFloat = 240
    var body: some View {
        FormRow(label, help: help) {
            Picker(label, selection: $selection) {
                if let noneTitle { Text(noneTitle).tag("") }
                ForEach(columns, id: \.self) { Text($0).tag($0) }
            }
            .pickerStyle(.menu).labelsHidden()
            .frame(maxWidth: density == .rail ? .infinity : width, alignment: .leading)
        }
    }
}

struct InlineColumnPicker: View {
    let label: String; @Binding var selection: String; let columns: [String]
    var body: some View {
        Picker(label, selection: $selection) { Text("—").tag(""); ForEach(columns, id: \.self) { Text($0).tag($0) } }.pickerStyle(.menu).fixedSize()
    }
}

struct DialStepper: View {
    let label: String; @Binding var value: Int; var range: ClosedRange<Int>; var step = 1
    var body: some View { HStack(spacing: 6) { Caption(label); NumberStepper(label: label, value: $value, range: range, step: step) } }
}

struct WellEditor: View {
    @Binding var text: String; var placeholder = ""; var height: CGFloat = 74
    var body: some View {
        ZStack(alignment: .topLeading) {
            TextEditor(text: $text).font(.callout.monospaced()).scrollContentBackground(.hidden).padding(6)
            if text.isEmpty && !placeholder.isEmpty {
                Text(placeholder).font(.callout.monospaced()).foregroundStyle(.tertiary).padding(.horizontal, 11).padding(.vertical, 6).allowsHitTesting(false)
            }
        }.frame(height: height).well()
    }
}

struct Caption: View {
    let text: String; var muted = false
    init(_ text: String, muted: Bool = false) { self.text = text; self.muted = muted }
    var body: some View { Text(text).font(.caption).foregroundStyle(muted ? Theme.mutedText : Color.secondary).fixedSize(horizontal: false, vertical: true) }
}

struct ValueRow: View {
    @Environment(\.workbenchDensity) private var density
    let label, value: String; var mono = false
    var body: some View {
        if density == .rail {
            VStack(alignment: .leading, spacing: 2) {
                Text(label).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                Text(value).font(mono ? .caption.monospaced() : .callout).textSelection(.enabled).lineLimit(3).truncationMode(.middle).help(value)
            }.frame(maxWidth: .infinity, alignment: .leading)
        } else {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(label).foregroundStyle(.secondary).frame(width: Theme.labelWidth, alignment: .leading)
                Text(value).font(mono ? .callout.monospaced() : .body).textSelection(.enabled).lineLimit(2).truncationMode(.middle).help(value)
                Spacer(minLength: 0)
            }
        }
    }
}

struct FilePickRow: View {
    let button: String; let path: String?; let placeholder: String; var revealLabel = "Show in Finder"; let choose: () -> Void
    init(button: String, path: String?, placeholder: String, revealLabel: String = "Show in Finder", choose: @escaping () -> Void) {
        self.button = button; self.path = path; self.placeholder = placeholder; self.revealLabel = revealLabel; self.choose = choose
    }
    init(language: Language, path: String?, placeholder: String, choose: @escaping () -> Void) {
        self.init(button: language.text("Choose…", "选择…"), path: path, placeholder: placeholder,
                  revealLabel: language.text("Show in Finder", "在访达中显示"), choose: choose)
    }
    var body: some View {
        HStack(spacing: 10) {
            Button(action: choose) { Label(button, systemImage: "folder") }
            if let path { PathChip(path: path, revealLabel: revealLabel) }
            else { Text(placeholder).font(.callout).foregroundStyle(.secondary) }
            Spacer(minLength: 0)
        }
    }
}

struct ClearablePathRow: View {
    let label, help, placeholder: String; let language: Language; @Binding var path: String?; var clearTitle: String? = nil; let pick: () -> String?
    var body: some View {
        FormRow(label, help: help) {
            HStack(spacing: 10) {
                FilePickRow(language: language, path: path, placeholder: placeholder) { if let p = pick() { path = p } }
                if path != nil { Button(clearTitle ?? language.text("Clear", "清除")) { path = nil }.controlSize(.small) }
            }
        }
    }
}

struct PathChip: View {
    let path: String; var revealLabel = "Show in Finder"
    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "doc").foregroundStyle(Theme.accent)
            Text((path as NSString).lastPathComponent).font(.callout.monospaced()).lineLimit(1).truncationMode(.middle)
            Button { revealInFinder(path) } label: { Image(systemName: "magnifyingglass.circle") }
                .buttonStyle(.borderless).help(revealLabel).accessibilityLabel(revealLabel)
        }
        .padding(.horizontal, 10).padding(.vertical, 4)
        .background(Theme.inset, in: Capsule()).overlay { Capsule().strokeBorder(Theme.hairline) }.help(path)
    }
}

struct ActionRow: View {
    let title: String; var symbol = "play.fill", hint = "", shortcut = ""; var running = false, disabled = false; let action: () -> Void
    init(title: String, symbol: String = "play.fill", hint: String = "", shortcut: String = "", running: Bool = false, disabled: Bool = false, action: @escaping () -> Void) {
        self.title = title; self.symbol = symbol; self.hint = hint; self.shortcut = shortcut; self.running = running; self.disabled = disabled; self.action = action
    }
    init(title: String, symbol: String = "play.fill", hint: String = "", shortcut: String = "", running: Bool = false, disabled: Bool = false, endEdit: Bool = false,
         task: @escaping @MainActor () async -> Void) {
        self.init(title: title, symbol: symbol, hint: hint, shortcut: shortcut, running: running, disabled: disabled) {
            if endEdit { endEditing() }
            Task { await task() }
        }
    }
    var body: some View {
        HStack(spacing: 12) {
            Button(action: action) { Label(title, systemImage: symbol) }.prominent().controlSize(.large).disabled(disabled)
            if running { ProgressView().controlSize(.small) }
            if !hint.isEmpty { Label(hint, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
            else if !shortcut.isEmpty { KeyCap(keys: shortcut) }
            Spacer(minLength: 0)
        }
    }
}

// MARK: - Numbers, Grids, Labels & Flow

func fmtVal(_ value: Double?, _ spec: String = "%.3f", scale: Double = 1) -> String {
    guard let value, value.isFinite else { return "—" }
    return String(format: spec, value * scale)
}

struct StatTile: View {
    let label, value: String; var detail = ""
    private var shape: RoundedRectangle { RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous) }
    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label).font(.caption).foregroundStyle(Theme.mutedText).lineLimit(1)
            Text(value).font(.title3.weight(.semibold)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.75).textSelection(.enabled)
            if !detail.isEmpty {
                Text(detail).font(.caption2).foregroundStyle(Theme.mutedText).lineLimit(1).truncationMode(.tail).help(detail)
            }
        }
        .padding(.horizontal, 11).padding(.vertical, 10)
        .frame(maxWidth: .infinity, minHeight: 68, maxHeight: .infinity, alignment: .topLeading)
        .background(Theme.inset, in: shape)
        .overlay { shape.strokeBorder(Theme.hairline, lineWidth: 0.75).allowsHitTesting(false) }
        .accessibilityElement(children: .combine)
    }
}

struct TileGrid: Layout {
    var minimum: CGFloat = 126, spacing: CGFloat = 10
    static func columns(width: CGFloat, count: Int, minimum: CGFloat, spacing: CGFloat) -> Int {
        guard count > 0 else { return 1 }; guard width.isFinite else { return count }
        let fit = max(1, min(count, Int((width + spacing) / (minimum + spacing))))
        return stride(from: fit, to: 1, by: -1).first { count % $0 == 0 } ?? fit
    }
    private func grid(width: CGFloat, subviews: Subviews) -> (cell: CGFloat, rows: [CGFloat], columns: Int) {
        let cols = Self.columns(width: width, count: subviews.count, minimum: minimum, spacing: spacing)
        let cell = max(0, (width - spacing * CGFloat(cols - 1)) / CGFloat(cols))
        let rows = stride(from: 0, to: subviews.count, by: cols).map { i in
            subviews[i..<min(i + cols, subviews.count)].map { $0.sizeThatFits(ProposedViewSize(width: cell, height: nil)).height }.max() ?? 0
        }
        return (cell, rows, cols)
    }
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let p = proposal.width ?? CGFloat(subviews.count) * (minimum + spacing)
        let w = p.isFinite ? p : CGFloat(subviews.count) * (minimum + spacing), g = grid(width: w, subviews: subviews)
        return CGSize(width: w, height: g.rows.reduce(0, +) + spacing * CGFloat(max(g.rows.count - 1, 0)))
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let g = grid(width: bounds.width, subviews: subviews); var y = bounds.minY
        for (row, h) in g.rows.enumerated() {
            for col in 0..<g.columns {
                let idx = row * g.columns + col; guard idx < subviews.count else { break }
                subviews[idx].place(at: CGPoint(x: bounds.minX + CGFloat(col) * (g.cell + spacing), y: y), proposal: ProposedViewSize(width: g.cell, height: h))
            }
            y += h + spacing
        }
    }
}

struct Pill: View {
    let text: String; var tone: Tone = .neutral; var symbol: String?
    var body: some View {
        HStack(spacing: 4) { Image(systemName: symbol ?? tone.symbol).imageScale(.small).foregroundStyle(tone.color); Text(text) }
            .font(.subheadline.weight(.medium)).lineLimit(1).fixedSize().padding(.horizontal, 8).padding(.vertical, 3)
            .background(tone.color.opacity(0.12), in: Capsule()).accessibilityElement(children: .combine)
    }
}

struct Chip: View {
    let text: String; var symbol: String?
    var body: some View {
        HStack(spacing: 4) { if let symbol { Image(systemName: symbol).imageScale(.small).foregroundStyle(Theme.accent) }; Text(text).lineLimit(1) }
            .font(.subheadline).padding(.horizontal, 8).padding(.vertical, 3)
            .background(Theme.inset, in: Capsule()).overlay { Capsule().strokeBorder(Theme.hairline) }
    }
}

struct KeyCap: View {
    let keys: String
    var body: some View {
        Text(keys).font(.subheadline.weight(.medium)).foregroundStyle(.secondary).fixedSize().padding(.horizontal, 6).padding(.vertical, 2)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 5)).overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(Theme.hairline) }
    }
}

struct IconTile: View {
    let symbol: String; var size: CGFloat = 28; var color: Color = Theme.accent
    var body: some View {
        Image(systemName: symbol).font(.system(size: size * 0.46, weight: .medium)).foregroundStyle(color).frame(width: size, height: size)
            .background(color.opacity(0.11), in: RoundedRectangle(cornerRadius: size * 0.27, style: .continuous)).accessibilityHidden(true)
    }
}

struct Flow: Layout {
    var spacing: CGFloat = 6
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize { arrange(width: proposal.width ?? .infinity, subviews: subviews).size }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (i, o) in arrange(width: bounds.width, subviews: subviews).origins.enumerated() {
            subviews[i].place(at: CGPoint(x: bounds.minX + o.x, y: bounds.minY + o.y), proposal: .unspecified)
        }
    }
    private func arrange(width: CGFloat, subviews: Subviews) -> (size: CGSize, origins: [CGPoint]) {
        var origins: [CGPoint] = [], x: CGFloat = 0, y: CGFloat = 0, line: CGFloat = 0, widest: CGFloat = 0
        for v in subviews {
            let sz = v.sizeThatFits(.unspecified)
            if x > 0, x + sz.width > width { x = 0; y += line + spacing; line = 0 }
            origins.append(CGPoint(x: x, y: y)); x += sz.width + spacing; widest = max(widest, x - spacing); line = max(line, sz.height)
        }
        return (CGSize(width: widest, height: y + line), origins)
    }
}

// MARK: - Messages, Engine Text & Files

struct EmptyState<Actions: View>: View {
    private let symbol, title, message: String; private let actions: Actions
    init(_ title: String, symbol: String, message: String = "", @ViewBuilder actions: () -> Actions) {
        self.title = title; self.symbol = symbol; self.message = message; self.actions = actions()
    }
    var body: some View {
        VStack(spacing: 16) {
            IconTile(symbol: symbol, size: 56)
            VStack(spacing: 6) {
                Text(title).font(.title3.weight(.semibold)).multilineTextAlignment(.center)
                if !message.isEmpty { Text(message).foregroundStyle(.secondary).multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true).frame(maxWidth: 420) }
            }
            actions
        }.padding(28).frame(maxWidth: .infinity)
    }
}
extension EmptyState where Actions == EmptyView {
    init(_ title: String, symbol: String, message: String = "") { self.init(title, symbol: symbol, message: message) { EmptyView() } }
}

struct EmptyCard<Actions: View>: View {
    private let title, symbol, message: String; private let actions: Actions
    init(_ title: String, symbol: String, message: String = "", @ViewBuilder actions: () -> Actions) {
        self.title = title; self.symbol = symbol; self.message = message; self.actions = actions()
    }
    var body: some View { EmptyState(title, symbol: symbol, message: message) { actions }.padding(.vertical, 12).surface() }
}
extension EmptyCard where Actions == EmptyView {
    init(_ title: String, symbol: String, message: String = "") { self.init(title, symbol: symbol, message: message) { EmptyView() } }
}

struct Notice<Actions: View>: View {
    private let title, message, closeLabel: String; private let tone: Tone; private let onClose: (() -> Void)?; private let actions: Actions
    init(_ title: String, message: String = "", tone: Tone, closeLabel: String = "", onClose: (() -> Void)? = nil, @ViewBuilder actions: () -> Actions) {
        self.title = title; self.message = message; self.tone = tone; self.closeLabel = closeLabel; self.onClose = onClose; self.actions = actions()
    }
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: tone.symbol).foregroundStyle(tone.color).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).fontWeight(.medium)
                if !message.isEmpty { Text(message).font(.callout).foregroundStyle(.secondary).textSelection(.enabled).lineLimit(8) }
            }.fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0); actions
            if let onClose { Button(action: onClose) { Image(systemName: "xmark") }.buttonStyle(.borderless).help(closeLabel).accessibilityLabel(closeLabel) }
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(tone.color.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
        .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(tone.color.opacity(0.28)) }
    }
}
extension Notice where Actions == EmptyView {
    init(_ title: String, message: String = "", tone: Tone, closeLabel: String = "", onClose: (() -> Void)? = nil) {
        self.init(title, message: message, tone: tone, closeLabel: closeLabel, onClose: onClose) { EmptyView() }
    }
}

struct MonoBlock: View {
    let text: String; var maxHeight: CGFloat? = nil; var wraps = false
    var body: some View {
        Group {
            if wraps { ViewThatFits(in: .vertical) { wrapped; ScrollView(.vertical) { wrapped } }.frame(maxHeight: maxHeight) }
            else if let maxHeight { ScrollView([.horizontal, .vertical]) { content }.frame(height: min(maxHeight, height)) }
            else { ScrollView(.horizontal) { content } }
        }.frame(maxWidth: .infinity, alignment: .leading).well()
    }
    private var height: CGFloat { CGFloat(text.split(separator: "\n", omittingEmptySubsequences: false).count) * 16 + 24 }
    private var content: some View { Text(text).font(.callout.monospaced()).textSelection(.enabled).fixedSize(horizontal: true, vertical: true).padding(12) }
    private var wrapped: some View { Text(text).font(.callout.monospaced()).textSelection(.enabled).fixedSize(horizontal: false, vertical: true).frame(maxWidth: .infinity, alignment: .leading).padding(12) }
}

struct CopyButton: View {
    let text, label, copiedLabel: String; @State private var copied = false
    var body: some View {
        Button {
            NSPasteboard.general.clearContents(); NSPasteboard.general.setString(text, forType: .string); copied = true
            Task { @MainActor in try? await Task.sleep(for: .seconds(1.5)); copied = false }
        } label: { Label(copied ? copiedLabel : label, systemImage: copied ? "checkmark" : "doc.on.doc") }.disabled(text.isEmpty)
    }
}

@MainActor func revealInFinder(_ path: String) { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
@MainActor func endEditing() { NSApp?.keyWindow?.makeFirstResponder(nil) }
@MainActor func chooseFile(_ types: [UTType]) -> String? {
    let p = NSOpenPanel(); p.allowedContentTypes = types; p.allowsMultipleSelection = false; return p.runModal() == .OK ? p.url?.path : nil
}
@MainActor func chooseFolder() -> String? {
    let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.allowsMultipleSelection = false; return p.runModal() == .OK ? p.url?.path : nil
}

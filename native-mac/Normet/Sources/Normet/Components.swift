import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// The pieces every panel is built from, so the whole window reads as one. They
/// take text already in the analyst's language and no numbers but the ones given.

// MARK: - Pages

/// A panel that scrolls: cards one under another, starting at the top of the
/// window and no wider than can be read.
struct Page<Content: View>: View {
    @ViewBuilder var content: () -> Content

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.gap) {
                content()
            }
            .padding(Theme.pagePadding)
            .frame(maxWidth: Theme.pageWidth, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }
}

/// A panel that fills the window, for a table that takes whatever height there is.
/// Top-aligned: a panel with nothing to show yet must not sink to the middle.
struct FixedPage<Content: View>: View {
    @ViewBuilder var content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.gap) {
            content()
        }
        .padding(Theme.pagePadding)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

// MARK: - Surfaces

private struct Surface: ViewModifier {
    let radius: CGFloat
    let clipped: Bool
    @Environment(\.colorScheme) private var scheme

    private var shape: RoundedRectangle {
        RoundedRectangle(cornerRadius: radius, style: .continuous)
    }

    @ViewBuilder
    func body(content: Content) -> some View {
        if clipped {
            ground(content.clipShape(shape))
        } else {
            ground(content)
        }
    }

    /// The shadow belongs to the shape alone, so the text on it is not drawn twice.
    private func ground(_ content: some View) -> some View {
        content
            .background {
                shape
                    .fill(Theme.card)
                    .shadow(color: .black.opacity(scheme == .dark ? 0 : 0.05), radius: 2, y: 1)
            }
            .overlay {
                shape.strokeBorder(Theme.hairline).allowsHitTesting(false)
            }
    }
}

extension View {
    /// The ground every card, chart and table stands on. `clipped` is for a view
    /// that draws to its own edges, as a `Table` does.
    func surface(radius: CGFloat = Theme.cardRadius, clipped: Bool = false) -> some View {
        modifier(Surface(radius: radius, clipped: clipped))
    }

    /// The one thing a card is for. Solid graphite/ivory primary CTA (1:1 parity with
    /// cume's `NativePrimaryButtonStyle`) so it never washes out in inactive windows.
    func prominent() -> some View {
        buttonStyle(NativePrimaryButtonStyle())
    }

    func nativePrimaryAction() -> some View {
        buttonStyle(NativePrimaryButtonStyle())
    }

    /// A well set into a card: monospaced engine text, an editor.
    func well(radius: CGFloat = Theme.controlRadius) -> some View {
        background(Theme.inset, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(Theme.hairline)
                    .allowsHitTesting(false)
            }
    }
}

private struct NativePrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlSize) private var controlSize

    func makeBody(configuration: Configuration) -> some View {
        let vPad: CGFloat = switch controlSize {
        case .mini: 3
        case .small: 5
        case .large: 9
        default: 6
        }
        let hPad: CGFloat = switch controlSize {
        case .mini: 8
        case .small: 10
        case .large: 16
        default: 12
        }
        configuration.label
            .font(controlSize == .small || controlSize == .mini
                  ? .callout.weight(.semibold) : .body.weight(.semibold))
            .foregroundStyle(isEnabled ? Theme.onAction : Theme.mutedText)
            .padding(.horizontal, hPad)
            .padding(.vertical, vPad)
            .background(
                RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                    .fill(isEnabled ? Theme.accentFill : Theme.inset)
            )
            .overlay {
                if !isEnabled {
                    RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
                        .strokeBorder(Theme.hairline)
                }
            }
            .opacity(configuration.isPressed ? 0.84 : 1)
    }
}

/// The line between a card's rows.
struct Rule: View {
    var body: some View {
        Rectangle()
            .fill(Theme.hairline)
            .frame(height: 1)
            .accessibilityHidden(true)
    }
}

/// A titled block: what it is, optionally a line about it and a control beside
/// them, then its content.
struct Card<Accessory: View, Content: View>: View {
    private let title: String?
    private let subtitle: String?
    private let accessory: Accessory
    private let content: Content

    init(
        _ title: String? = nil, subtitle: String? = nil,
        @ViewBuilder content: () -> Content,
        @ViewBuilder accessory: () -> Accessory
    ) {
        self.title = title
        self.subtitle = subtitle
        self.content = content()
        self.accessory = accessory()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let title {
                CardHeader(title, subtitle: subtitle) { accessory }
            }
            content
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .surface()
    }
}

extension Card where Accessory == EmptyView {
    init(
        _ title: String? = nil, subtitle: String? = nil,
        @ViewBuilder content: () -> Content
    ) {
        self.init(title, subtitle: subtitle, content: content) { EmptyView() }
    }
}

/// A card's heading.
struct CardHeader<Accessory: View>: View {
    private let title: String
    private let subtitle: String?
    private let accessory: Accessory

    init(_ title: String, subtitle: String? = nil, @ViewBuilder accessory: () -> Accessory) {
        self.title = title
        self.subtitle = subtitle
        self.accessory = accessory()
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.headline)
                    .accessibilityAddTraits(.isHeader)
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
            accessory
        }
    }
}

extension CardHeader where Accessory == EmptyView {
    init(_ title: String, subtitle: String? = nil) {
        self.init(title, subtitle: subtitle) { EmptyView() }
    }
}

/// A panel's own controls, in one strip under the window's toolbar.
struct PanelBar<Content: View>: View {
    @ViewBuilder var content: () -> Content

    var body: some View {
        HStack(spacing: 12) {
            content()
        }
        .frame(maxWidth: .infinity, minHeight: 28, alignment: .leading)
    }
}

// MARK: - Forms

/// One setting: what it is (and what it does) on the left, its control on the
/// right of a shared label column, so the controls of a card line up.
struct FormRow<Control: View>: View {
    private let label: String
    private let help: String
    private let control: Control

    init(_ label: String, help: String = "", @ViewBuilder control: () -> Control) {
        self.label = label
        self.help = help
        self.control = control()
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(label)
                .foregroundStyle(.secondary)
                .frame(width: Theme.labelWidth, alignment: .leading)
            VStack(alignment: .leading, spacing: 4) {
                control
                if !help.isEmpty {
                    Text(help)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
        }
        .frame(minHeight: 28)
    }
}

/// A choice of a few things that are all visible at once.
struct Segments<Value: Hashable>: View {
    let label: String
    @Binding var selection: Value
    let options: [(value: Value, title: String)]

    var body: some View {
        Picker(label, selection: $selection) {
            ForEach(options, id: \.value) { option in
                Text(option.title).tag(option.value)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .fixedSize()
    }
}

/// A value under its label, for a path or a state that is read and copied, not set.
struct ValueRow: View {
    let label: String
    let value: String
    var mono = false

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(label)
                .foregroundStyle(.secondary)
                .frame(width: Theme.labelWidth, alignment: .leading)
            Text(value)
                .font(mono ? .callout.monospaced() : .body)
                .textSelection(.enabled)
                .lineLimit(2)
                .truncationMode(.middle)
                .help(value)
            Spacer(minLength: 0)
        }
    }
}

/// A file the step reads: a button to choose it, and what is chosen, with a way to
/// show it in the Finder.
struct FilePickRow: View {
    let button: String
    let path: String?
    let placeholder: String
    var revealLabel = "Show in Finder"
    let choose: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Button(action: choose) { Label(button, systemImage: "folder") }
            if let path {
                PathChip(path: path, revealLabel: revealLabel)
            } else {
                Text(placeholder)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
    }
}

/// A file's name in a capsule; the full path is its tooltip.
struct PathChip: View {
    let path: String
    var revealLabel = "Show in Finder"

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "doc")
                .foregroundStyle(Theme.accent)
            Text((path as NSString).lastPathComponent)
                .font(.callout.monospaced())
                .lineLimit(1)
                .truncationMode(.middle)
            Button {
                revealInFinder(path)
            } label: {
                Image(systemName: "magnifyingglass.circle")
            }
            .buttonStyle(.borderless)
            .help(revealLabel)
            .accessibilityLabel(revealLabel)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(Theme.inset, in: Capsule())
        .overlay { Capsule().strokeBorder(Theme.hairline) }
        .help(path)
    }
}

/// The step's action and, while it cannot run, what is missing.
struct ActionRow: View {
    let title: String
    var symbol = "play.fill"
    var hint: String = ""
    /// The key equivalent, shown while there is nothing to explain.
    var shortcut: String = ""
    var running = false
    var disabled = false
    let action: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Button(action: action) {
                Label(title, systemImage: symbol)
            }
            .prominent()
            .controlSize(.large)
            .disabled(disabled)
            if running { ProgressView().controlSize(.small) }
            if !hint.isEmpty {
                Label(hint, systemImage: "info.circle")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else if !shortcut.isEmpty {
                KeyCap(keys: shortcut)
            }
            Spacer(minLength: 0)
        }
    }
}

// MARK: - Numbers

/// One headline number on an inset tile.
struct StatTile: View {
    let label: String
    let value: String
    var detail: String = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption)
                .foregroundStyle(Theme.mutedText)
                .lineLimit(1)
            Text(value)
                .font(.title3.weight(.semibold))
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.7)
                .textSelection(.enabled)
            if !detail.isEmpty {
                Text(detail)
                    .font(.caption2)
                    .foregroundStyle(Theme.mutedText)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Theme.inset, in: RoundedRectangle(cornerRadius: Theme.controlRadius))
        .accessibilityElement(children: .combine)
    }
}

/// Tiles in equal columns and equal-height rows. Where they do not fit one row, the
/// column count that fills every row is preferred (six wrap 3 + 3, not 5 + 1).
struct TileGrid: Layout {
    var minimum: CGFloat = 126
    var spacing: CGFloat = 10

    static func columns(width: CGFloat, count: Int, minimum: CGFloat, spacing: CGFloat) -> Int {
        guard count > 0 else { return 1 }
        guard width.isFinite else { return count }
        let fit = max(1, min(count, Int((width + spacing) / (minimum + spacing))))
        return stride(from: fit, to: 1, by: -1).first { count % $0 == 0 } ?? fit
    }

    private func grid(width: CGFloat, subviews: Subviews) -> (cell: CGFloat, rows: [CGFloat], columns: Int) {
        let columns = Self.columns(
            width: width, count: subviews.count, minimum: minimum, spacing: spacing)
        let cell = max(0, (width - spacing * CGFloat(columns - 1)) / CGFloat(columns))
        let rows = stride(from: 0, to: subviews.count, by: columns).map { first in
            subviews[first..<min(first + columns, subviews.count)]
                .map { $0.sizeThatFits(ProposedViewSize(width: cell, height: nil)).height }
                .max() ?? 0
        }
        return (cell, rows, columns)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let proposed = proposal.width ?? CGFloat(subviews.count) * (minimum + spacing)
        let width = proposed.isFinite ? proposed : CGFloat(subviews.count) * (minimum + spacing)
        let grid = grid(width: width, subviews: subviews)
        let height = grid.rows.reduce(0, +) + spacing * CGFloat(max(grid.rows.count - 1, 0))
        return CGSize(width: width, height: height)
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        let grid = grid(width: bounds.width, subviews: subviews)
        var y = bounds.minY
        for (row, height) in grid.rows.enumerated() {
            for column in 0..<grid.columns {
                let index = row * grid.columns + column
                guard index < subviews.count else { break }
                subviews[index].place(
                    at: CGPoint(x: bounds.minX + CGFloat(column) * (grid.cell + spacing), y: y),
                    proposal: ProposedViewSize(width: grid.cell, height: height))
            }
            y += height + spacing
        }
    }
}

// MARK: - Labels

/// A state in a word. Its colour is only ever on the symbol.
struct Pill: View {
    let text: String
    var tone: Tone = .neutral
    /// Nil takes the tone's own.
    var symbol: String?

    var body: some View {
        HStack(spacing: 4) {
            Image(systemName: symbol ?? tone.symbol)
                .imageScale(.small)
                .foregroundStyle(tone.color)
            Text(text)
        }
        .font(.subheadline.weight(.medium))
        .lineLimit(1)
        .fixedSize()
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(tone.color.opacity(0.12), in: Capsule())
        .accessibilityElement(children: .combine)
    }
}

/// A short fact with no state to it: a column, a file type.
struct Chip: View {
    let text: String
    var symbol: String?

    var body: some View {
        HStack(spacing: 4) {
            if let symbol {
                Image(systemName: symbol)
                    .imageScale(.small)
                    .foregroundStyle(Theme.accent)
            }
            Text(text).lineLimit(1)
        }
        .font(.subheadline)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Theme.inset, in: Capsule())
        .overlay { Capsule().strokeBorder(Theme.hairline) }
    }
}

/// A key, as the keyboard draws one.
struct KeyCap: View {
    let keys: String

    var body: some View {
        Text(keys)
            .font(.subheadline.weight(.medium))
            .foregroundStyle(.secondary)
            .fixedSize()
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 5))
            .overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(Theme.hairline) }
    }
}

/// A symbol on a square of the accent's wash: what a list of unlike things (a
/// command, an example, a step) has at the start of each line.
struct IconTile: View {
    let symbol: String
    var size: CGFloat = 28
    var color: Color = Theme.accent

    var body: some View {
        Image(systemName: symbol)
            .font(.system(size: size * 0.46, weight: .medium))
            .foregroundStyle(color)
            .frame(width: size, height: size)
            .background(
                color.opacity(0.11),
                in: RoundedRectangle(cornerRadius: size * 0.27, style: .continuous)
            )
            .accessibilityHidden(true)
    }
}

/// Chips and pills that wrap onto as many lines as they need.
struct Flow: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(width: proposal.width ?? .infinity, subviews: subviews).size
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        let placed = arrange(width: bounds.width, subviews: subviews)
        for (index, origin) in placed.origins.enumerated() {
            subviews[index].place(
                at: CGPoint(x: bounds.minX + origin.x, y: bounds.minY + origin.y),
                proposal: .unspecified)
        }
    }

    private func arrange(width: CGFloat, subviews: Subviews) -> (size: CGSize, origins: [CGPoint]) {
        var origins: [CGPoint] = []
        var x: CGFloat = 0
        var y: CGFloat = 0
        var line: CGFloat = 0
        var widest: CGFloat = 0
        for view in subviews {
            let size = view.sizeThatFits(.unspecified)
            if x > 0, x + size.width > width {
                x = 0
                y += line + spacing
                line = 0
            }
            origins.append(CGPoint(x: x, y: y))
            x += size.width + spacing
            widest = max(widest, x - spacing)
            line = max(line, size.height)
        }
        return (CGSize(width: widest, height: y + line), origins)
    }
}

// MARK: - Messages

/// What a panel says when it has nothing to show: what is missing, why, and the
/// one or two things to do about it.
struct EmptyState<Actions: View>: View {
    private let symbol: String
    private let title: String
    private let message: String
    private let actions: Actions

    init(
        _ title: String, symbol: String, message: String = "",
        @ViewBuilder actions: () -> Actions
    ) {
        self.title = title
        self.symbol = symbol
        self.message = message
        self.actions = actions()
    }

    var body: some View {
        VStack(spacing: 16) {
            IconTile(symbol: symbol, size: 56)
            VStack(spacing: 6) {
                Text(title)
                    .font(.title3.weight(.semibold))
                    .multilineTextAlignment(.center)
                if !message.isEmpty {
                    Text(message)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: 420)
                }
            }
            actions
        }
        .padding(28)
        .frame(maxWidth: .infinity)
    }
}

extension EmptyState where Actions == EmptyView {
    init(_ title: String, symbol: String, message: String = "") {
        self.init(title, symbol: symbol, message: message) { EmptyView() }
    }
}

/// An empty state standing on its own card: where a result will appear.
struct EmptyCard<Actions: View>: View {
    private let title: String
    private let symbol: String
    private let message: String
    private let actions: Actions

    init(
        _ title: String, symbol: String, message: String = "",
        @ViewBuilder actions: () -> Actions
    ) {
        self.title = title
        self.symbol = symbol
        self.message = message
        self.actions = actions()
    }

    var body: some View {
        EmptyState(title, symbol: symbol, message: message) { actions }
            .padding(.vertical, 12)
            .surface()
    }
}

extension EmptyCard where Actions == EmptyView {
    init(_ title: String, symbol: String, message: String = "") {
        self.init(title, symbol: symbol, message: message) { EmptyView() }
    }
}

/// Something the analyst should read where they are looking: an error, a file that
/// was written.
struct Notice<Actions: View>: View {
    private let title: String
    private let message: String
    private let tone: Tone
    private let closeLabel: String
    private let onClose: (() -> Void)?
    private let actions: Actions

    init(
        _ title: String, message: String = "", tone: Tone,
        closeLabel: String = "", onClose: (() -> Void)? = nil,
        @ViewBuilder actions: () -> Actions
    ) {
        self.title = title
        self.message = message
        self.tone = tone
        self.closeLabel = closeLabel
        self.onClose = onClose
        self.actions = actions()
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: tone.symbol)
                .foregroundStyle(tone.color)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).fontWeight(.medium)
                if !message.isEmpty {
                    Text(message)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .lineLimit(8)
                }
            }
            .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            actions
            if let onClose {
                Button(action: onClose) {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.borderless)
                .help(closeLabel)
                .accessibilityLabel(closeLabel)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(tone.color.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
        .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(tone.color.opacity(0.28)) }
    }
}

extension Notice where Actions == EmptyView {
    init(
        _ title: String, message: String = "", tone: Tone,
        closeLabel: String = "", onClose: (() -> Void)? = nil
    ) {
        self.init(
            title, message: message, tone: tone, closeLabel: closeLabel, onClose: onClose
        ) { EmptyView() }
    }
}

// MARK: - Engine text

/// Text the engine wrote (a reading, a log), monospaced on an inset well. It scrolls
/// sideways rather than wrapping, so the engine's aligned tables stay aligned; a log
/// tail sets `wraps`, so the end of a long error line is not left off screen.
struct MonoBlock: View {
    let text: String
    var maxHeight: CGFloat? = nil
    var wraps = false

    var body: some View {
        Group {
            if wraps {
                ViewThatFits(in: .vertical) {
                    wrapped
                    ScrollView(.vertical) { wrapped }
                }
                .frame(maxHeight: maxHeight)
            } else if let maxHeight {
                ScrollView([.horizontal, .vertical]) { content }
                    .frame(height: min(maxHeight, height))
            } else {
                ScrollView(.horizontal) { content }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .well()
    }

    /// The text's own height, so a short reading does not sit in a tall box.
    private var height: CGFloat {
        CGFloat(text.split(separator: "\n", omittingEmptySubsequences: false).count) * 16 + 24
    }

    private var content: some View {
        Text(text)
            .font(.callout.monospaced())
            .textSelection(.enabled)
            .fixedSize(horizontal: true, vertical: true)
            .padding(12)
    }

    private var wrapped: some View {
        Text(text)
            .font(.callout.monospaced())
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
    }
}

/// Copy a text to the clipboard, saying so for a moment.
struct CopyButton: View {
    let text: String
    let label: String
    let copiedLabel: String
    @State private var copied = false

    var body: some View {
        Button {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            copied = true
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(1.5))
                copied = false
            }
        } label: {
            Label(copied ? copiedLabel : label, systemImage: copied ? "checkmark" : "doc.on.doc")
        }
        .disabled(text.isEmpty)
    }
}

// MARK: - Files

@MainActor
func revealInFinder(_ path: String) {
    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
}

/// Commit a field that is still being edited: a button does not take the focus
/// from it, so the number just typed would otherwise not count.
@MainActor
func endEditing() {
    NSApp?.keyWindow?.makeFirstResponder(nil)
}

/// One open dialog for every step that reads a file.
@MainActor
func chooseFile(_ types: [UTType]) -> String? {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = types
    panel.allowsMultipleSelection = false
    return panel.runModal() == .OK ? panel.url?.path : nil
}

/// The same dialog, choosing a folder (a meteorology cache or work directory).
@MainActor
func chooseFolder() -> String? {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.allowsMultipleSelection = false
    return panel.runModal() == .OK ? panel.url?.path : nil
}

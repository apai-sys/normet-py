import AppKit
import Foundation
import SwiftUI

/// Launch flags: optional panel, data path/example, offscreen snapshot folder, or `--selftest`.
struct LaunchOptions: Sendable, Equatable {
    var panel: Panel?
    var open: String?
    var example: String?
    var snapshot: String?
    /// `--appearance light|dark` and `--language en|zh`.
    var appearance: String?
    var language: Language?
    /// `--assistant`: draw the assistant's column in the offscreen render.
    var assistant = false
    /// `--decomposition PATH`: a result to draw on the Decompose page.
    var decomposition: String?
    /// `--result PATH`: a normalised result to draw on Normalise, Trend, Events and Rolling.
    var result: String?
    /// `--engine standard|mc|dml|ox|regime`: the Normalise method the render shows.
    var engine: String?
    /// `--decompose-method emission|meteorology`: the split the Decompose page shows.
    var decomposeMethod: String?
    /// `--session PATH`: open a saved session before rendering or showing the window.
    var session: String?
    /// `--snapshot-size 1180x1400`: a render tall enough for a long page.
    var snapshotSize: CGSize?
    var selftest = false
    var selftestRepo: String?

    init(arguments: [String] = CommandLine.arguments) {
        var index = 1
        while index < arguments.count {
            let flag = arguments[index]
            let value = index + 1 < arguments.count ? arguments[index + 1] : nil
            switch flag {
            case "--panel":
                if let value { panel = Panel(rawValue: value) }
                index += 2
            case "--open":
                open = value
                index += 2
            case "--example":
                example = value
                index += 2
            case "--snapshot":
                snapshot = value
                index += 2
            case "--appearance":
                appearance = value
                index += 2
            case "--language":
                if let value { language = Language(rawValue: value) }
                index += 2
            case "--assistant":
                assistant = true
                index += 1
            case "--decomposition":
                decomposition = value
                index += 2
            case "--result":
                result = value
                index += 2
            case "--engine":
                engine = value
                index += 2
            case "--decompose-method":
                decomposeMethod = value
                index += 2
            case "--session":
                session = value
                index += 2
            case "--snapshot-size":
                if let parts = value?.split(separator: "x").compactMap({ Double($0) }),
                    parts.count == 2
                {
                    snapshotSize = CGSize(width: parts[0], height: parts[1])
                }
                index += 2
            case "--selftest":
                selftest = true
                if let value, !value.hasPrefix("--") {
                    selftestRepo = value
                    index += 2
                } else {
                    index += 1
                }
            default:
                index += 1
            }
        }
    }
}

/// Draws every panel offscreen via an NSWindow + `cacheDisplay` so AppKit-backed controls
/// (`Table`, `Slider`, buttons) render cleanly instead of placeholders.
@MainActor
enum Snapshot {
    static let size = CGSize(width: 1180, height: 780)
    static let assistantWidth: CGFloat = 360

    static func writeAll(
        _ model: AppModel, to folder: String, size canvasSize: CGSize = Snapshot.size
    ) -> Int {
        let url = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var canvas = canvasSize
        if model.showAssistant { canvas.width += assistantWidth }
        var written = 0
        for (index, panel) in Panel.allCases.enumerated() {
            model.panel = panel
            let view = WindowCanvas(model: model)
                .frame(width: canvas.width, height: canvas.height)
                .background(Theme.canvas)
                .foregroundStyle(Theme.text)
                .tint(Theme.accent)
                // Draw controls as the key window does, not greyed out.
                .environment(\.controlActiveState, .key)
            guard let png = renderPNG(view, size: canvas) else { continue }
            let name = String(format: "%02d_%@.png", index, panel.rawValue)
            try? png.write(to: url.appendingPathComponent(name))
            written += 1
        }
        return written
    }

    private static func renderPNG(_ view: some View, size: CGSize) -> Data? {
        let rect = NSRect(origin: .zero, size: size)
        let window = NSWindow(
            contentRect: rect,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.appearance = NSApp.appearance
        let host = NSHostingView(rootView: view)
        host.frame = rect
        window.contentView = host
        window.layoutIfNeeded()
        host.layoutSubtreeIfNeeded()
        // Long enough for a `Table`, a chart and a view's own `.task` to settle.
        RunLoop.main.run(until: Date().addingTimeInterval(0.35))
        guard let targetView = window.contentView,
            let rep = targetView.bitmapImageRepForCachingDisplay(in: targetView.bounds)
        else { return nil }
        targetView.cacheDisplay(in: targetView.bounds, to: rep)
        return rep.representation(using: .png, properties: [:])
    }
}

/// The window's three columns without the window, so a snapshot reads as the app does.
struct WindowCanvas: View {
    @Bindable var model: AppModel

    var body: some View {
        let panel = model.panel ?? .overview
        HStack(spacing: 0) {
            Sidebar(model: model)
                .frame(width: 230)
            Divider()
            VStack(alignment: .leading, spacing: 0) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(panel.title(model.language)).font(.headline)
                    if let table = model.table {
                        Text((table.source as NSString).lastPathComponent)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, Theme.pagePadding)
                .frame(maxWidth: .infinity, minHeight: 52, alignment: .leading)
                .background(Theme.card)
                Rule()
                DetailColumn(model: model)
            }
            if model.showAssistant {
                Divider()
                AssistantPanel(model: model)
                    .frame(width: Snapshot.assistantWidth)
            }
        }
    }
}

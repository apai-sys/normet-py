import AppKit
import Foundation
import SwiftUI

/// Launch flags: optional panel, data path/example, offscreen snapshot folder, or `--selftest`.
struct LaunchOptions: Sendable, Equatable {
    var panel: Panel?
    var open: String?
    var example: String?
    var snapshot: String?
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
    static let size = CGSize(width: 1120, height: 760)

    static func writeAll(_ model: AppModel, to folder: String) -> Int {
        let url = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var written = 0
        for (index, panel) in Panel.allCases.enumerated() {
            model.panel = panel
            let view = PanelCanvas(model: model, panel: panel)
                .frame(width: size.width, height: size.height)
                .background(Theme.canvas)
                .foregroundStyle(Theme.text)
                .tint(Theme.accent)
            guard let png = renderPNG(view, size: size) else { continue }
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
        let host = NSHostingView(rootView: view)
        host.frame = rect
        window.contentView = host
        window.layoutIfNeeded()
        host.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        guard let targetView = window.contentView,
            let rep = targetView.bitmapImageRepForCachingDisplay(in: targetView.bounds)
        else { return nil }
        targetView.cacheDisplay(in: targetView.bounds, to: rep)
        return rep.representation(using: .png, properties: [:])
    }
}

/// One panel with the window's chrome around it, so a snapshot reads as the app does.
struct PanelCanvas: View {
    @Bindable var model: AppModel
    var panel: Panel

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: panel.symbol)
                    .foregroundStyle(.secondary)
                Text(panel.title(model.language))
                    .font(.title2.weight(.semibold))
                Spacer()
            }
            .padding(.horizontal, 24)
            .padding(.top, 18)
            .padding(.bottom, 10)
            Divider()
            PanelBody(model: model, panel: panel)
                .padding(24)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
    }
}

/// The switch the window's detail column uses, without the window.
struct PanelBody: View {
    @Bindable var model: AppModel
    var panel: Panel

    var body: some View {
        switch panel {
        case .data: DataPanel(model: model)
        case .model: ModelPanel(model: model)
        case .normalise: NormalisePanel(model: model)
        case .decompose: DecomposePanel(model: model)
        case .trend: TrendPanel(model: model)
        case .events: EventsPanel(model: model)
        case .worldModel: WorldModelPanel(model: model)
        case .rolling: RollingPanel(model: model)
        case .pdp: PDPPanel(model: model)
        case .uncertainty: UncertaintyPanel(model: model)
        case .scm: SCMPanel(model: model)
        case .benchmark: BenchmarkPanel(model: model)
        case .polar: PolarPanel(model: model)
        case .report: ReportPanel(model: model)
        case .network: NetworkPanel(model: model)
        case .transport: TransportPanel(model: model)
        case .dataStudio: DataStudioPanel(model: model)
        case .assistant: AssistantPanel(model: model)
        case .jobs: JobsPanel(model: model)
        case .methods: MethodsPanel(model: model)
        case .settings: SettingsPanel(model: model)
        }
    }
}

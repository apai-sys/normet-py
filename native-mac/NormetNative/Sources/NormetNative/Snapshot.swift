import AppKit
import Foundation
import SwiftUI

/// What the app was launched with.
///
/// Three switches, all optional: a panel to open on, a table to load, and a
/// folder to render every panel into. The last is the visual check — it draws
/// the panels offscreen, so a screenshot of the app's own views needs no window,
/// no focus and no screen recording permission:
///
///     NormetNative --snapshot /tmp/shots --example my1
struct LaunchOptions: Sendable, Equatable {
    var panel: Panel?
    var open: String?
    var example: String?
    var snapshot: String?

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
            default:
                index += 1
            }
        }
    }
}

/// Draws one panel at a fixed size and writes it as a PNG.
@MainActor
enum Snapshot {
    static let size = CGSize(width: 1120, height: 760)

    /// Every panel, in the sidebar's order, as `<folder>/<index>_<panel>.png`.
    static func writeAll(_ model: AppModel, to folder: String) -> Int {
        let url = URL(fileURLWithPath: folder, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var written = 0
        for (index, panel) in Panel.allCases.enumerated() {
            model.panel = panel
            let view = PanelCanvas(model: model, panel: panel)
                .frame(width: size.width, height: size.height)
                .background(Color(nsColor: .windowBackgroundColor))
            let renderer = ImageRenderer(content: view)
            renderer.scale = 2
            guard let image = renderer.nsImage,
                  let tiff = image.tiffRepresentation,
                  let bitmap = NSBitmapImageRep(data: tiff),
                  let png = bitmap.representation(using: .png, properties: [:])
            else { continue }
            let name = String(format: "%02d_%@.png", index, panel.rawValue)
            try? png.write(to: url.appendingPathComponent(name))
            written += 1
        }
        return written
    }
}

/// One panel with the window's chrome around it, so a snapshot reads as the app
/// does: the section's title above, the panel's own content below.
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
            // No ScrollView here: `ImageRenderer` draws one as its own empty
            // box, so the panel's content would not appear at all. The panels fit
            // the snapshot size; a long one is clipped, which is what a review
            // of the layout needs anyway.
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

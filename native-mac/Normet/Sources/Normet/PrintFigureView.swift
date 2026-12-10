import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Publication chemistry typography (Unicode sub/superscripts for Swift Charts & labels)

enum ChemicalFormula {
    private static let replacements: [(String, String)] = [
        ("PM2.5", "PM₂.₅"), ("PM10", "PM₁₀"), ("PM1", "PM₁"),
        ("SO42-", "SO₄²⁻"), ("NO3-", "NO₃⁻"), ("NH4+", "NH₄⁺"), ("Ca2+", "Ca²⁺"), ("Mg2+", "Mg²⁺"),
        ("NO2", "NO₂"), ("SO2", "SO₂"), ("O3", "O₃"), ("CO2", "CO₂"), ("CH4", "CH₄"),
        ("N2O", "N₂O"), ("NOx", "NOₓ"), ("Ox", "Oₓ"), ("NH3", "NH₃"), ("H2S", "H₂S"),
        ("HNO3", "HNO₃"), ("H2SO4", "H₂SO₄"),
    ]

    /// Formats common air-quality species in *text* with publication Unicode sub/superscripts.
    static func format(_ text: String) -> String {
        guard !text.isEmpty else { return text }
        var out = text
        for (plain, pretty) in replacements {
            if out == plain { return pretty }
            let pattern = "(?<![A-Za-z0-9_])" + NSRegularExpression.escapedPattern(for: plain) + "(?![A-Za-z0-9_])"
            if let rx = try? NSRegularExpression(pattern: pattern) {
                out = rx.stringByReplacingMatches(in: out, range: NSRange(out.startIndex..., in: out), withTemplate: pretty)
            }
        }
        return out
    }
}

// MARK: - Print presets, preflight findings, and preview models

struct PrintFigureRequest: Identifiable, Equatable, Sendable {
    var id: String { kind }
    let kind: String
}

struct PrintFigurePreset: Identifiable, Equatable, Sendable {
    let key, title, source: String
    let widths: [String: Double]
    let minWidth, maxWidth, maxHeight: Double?
    let text, ticks, titleSize: Double?
    let label: String?
    let labelBold: Bool
    let labelSize: Double?
    let dpi: Int
    let formats: [String]
    let notes: [String]

    var id: String { key }
    var columns: [String] { widths.sorted { ($0.value, $0.key) < ($1.value, $1.key) }.map(\.key) }

    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let key = o.s("key") else { return nil }
        var w: [String: Double] = [:]
        if let rawW = o["widths"]?.objectValue {
            for (k, v) in rawW { if let d = v.doubleValue { w[k] = d } }
        }
        self.key = key
        self.title = o.s("title", key)
        self.source = o.s("source", "")
        self.widths = w
        self.minWidth = o.d("min_width")
        self.maxWidth = o.d("max_width")
        self.maxHeight = o.d("max_height")
        self.text = o.d("text")
        self.ticks = o.d("ticks")
        self.titleSize = o.d("title_size")
        self.label = o.s("label")
        self.labelBold = o.b("label_bold", true)
        self.labelSize = o.d("label_size")
        self.dpi = o.i("dpi", 300)
        self.formats = o.strs("formats")
        self.notes = o.strs("notes")
    }
}

struct PrintFinding: Identifiable, Equatable, Sendable {
    let id = UUID()
    let ok: Bool
    let about: String
    let said: String

    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let about = o.s("about") else { return nil }
        self.ok = o.b("ok", false)
        self.about = about
        self.said = o.s("said", "")
    }
}

struct PrintFigurePreview: Equatable, Sendable {
    let presetTitle: String
    let column: String?
    let widthMM: Double?
    let heightMM: Double?
    let out: String?
    let dataURL: String?
    let findings: [PrintFinding]
    let text: String

    init(_ value: JSONValue) {
        let o = value.objectValue ?? [:]
        self.presetTitle = o.s("preset_title", o.s("preset", ""))
        self.column = o.s("column")
        self.widthMM = o.d("width_mm")
        self.heightMM = o.d("height_mm")
        self.out = o.s("out")
        self.dataURL = o.s("data_url")
        self.findings = o.arr("findings").compactMap(PrintFinding.init)
        self.text = o.s("text", "")
    }
}

private struct PrintPlan: Equatable {
    var kind: String
    var preset: String
    var column: String
    var widthMM: Double?
    var heightMM: Double?
    var labels: String?
    var labelBold: Bool
    var labelStart: String
    var formulas: Bool
    var titles: Bool
    var customTitle: String
    var textScale: Double
    var legend: String
    var legendColumns: Int
    var legendFrame: String
    var lineWidth: Double
    var dpi: Int
}

enum PrintColumns {
    static func label(_ column: String, _ L: Language) -> String {
        switch column {
        case "single column": L.text("single column", "单栏")
        case "1.5 columns": L.text("1.5 columns", "1.5 栏")
        case "double column": L.text("double column", "双栏")
        case "least width": L.text("least width", "最小宽度")
        default: column
        }
    }
}

enum PrintFindingNames {
    static func label(_ about: String, _ L: Language) -> String {
        switch about {
        case "width": L.text("Width", "宽度")
        case "height": L.text("Height", "高度")
        case "text": L.text("Smallest text", "最小文字")
        case "script": L.text("Smallest sub/superscript", "最小上下标")
        case "largest text": L.text("Largest text", "最大文字")
        case "face": L.text("Typeface", "字体")
        case "tick labels": L.text("Tick labels", "刻度标签")
        case "panels": L.text("Panels", "子图数量")
        default: about
        }
    }
}

private let printLabelStyles: [(style: String?, en: String, zh: String)] = [
    (nil, "None (guide default)", "无（按指南默认）"),
    ("a", "a  b  c", "a  b  c"),
    ("(a)", "(a)  (b)  (c)", "(a)  (b)  (c)"),
    ("A", "A  B  C", "A  B  C"),
    ("(A)", "(A)  (B)  (C)", "(A)  (B)  (C)"),
]

private let printLegendPlaces: [(value: String, en: String, zh: String)] = [
    ("keep", "As drawn", "按原样"),
    ("best", "Best fit", "自动（最佳）"),
    ("upper right", "Upper right", "右上"),
    ("upper left", "Upper left", "左上"),
    ("lower right", "Lower right", "右下"),
    ("lower left", "Lower left", "左下"),
]

private func formatMM(_ value: Double) -> String {
    value == value.rounded() ? String(format: "%.0f", value) : String(format: "%.1f", value)
}

// MARK: - Compact trigger button embedded in chart cards

struct PrintFigureButton: View {
    @Bindable var model: AppModel
    let kind: String
    var compact = false
    private var L: Language { model.language }

    var body: some View {
        Button {
            model.openPrintFigure(kind: kind)
        } label: {
            HStack(spacing: 4) {
                Image(systemName: "printer")
                    .font(.system(size: compact ? 10 : 10.5, weight: .medium))
                if !compact {
                    Text(L.text("Publication…", "出版图…"))
                        .font(.caption2.weight(.medium))
                }
            }
            .foregroundStyle(Theme.text)
            .padding(.horizontal, compact ? 6 : 8)
            .padding(.vertical, 3.5)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
        }
        .buttonStyle(.plain)
        .disabled(!model.availableFigureKinds.contains(kind))
        .help(L.text("Open publication figure studio (Elsevier / Nature / Copernicus / ACS) & export PDF/SVG/EPS/TIFF/PNG (⇧⌘P)",
                     "打开期刊出版图排版与导出（Elsevier / Nature / Copernicus / ACS，支持 PDF/SVG/EPS/TIFF/PNG，快捷键 ⇧⌘P）"))
    }
}

// MARK: - Live publication figure studio sheet (1:1 parity with cume's PrintFigureView)

struct PrintFigureView: View {
    @Bindable var model: AppModel
    @Environment(\.dismiss) private var dismiss
    let initialKind: String

    @State private var selectedKind = ""
    @State private var presets: [PrintFigurePreset] = []
    @State private var presetsError: String?
    @State private var presetKey = "elsevier"
    @State private var column = ""
    @State private var customWidthText = ""
    @State private var heightText = ""
    @State private var labelStyle = 2 // "(a)"
    @State private var labelBold = false
    @State private var labelStart = "a"
    @State private var formulas = true
    @State private var titles = false
    @State private var customTitle = ""
    @State private var textScale = 1.0
    @State private var legendPlace = "keep"
    @State private var legendColumns = 1
    @State private var legendFrame = "keep"
    @State private var lineWidth: Double = 0
    @State private var dpi = 300

    @State private var zoomMode = "fit"
    @State private var shown: PrintFigurePreview?
    @State private var plan: PrintPlan?
    @State private var layingOut = false
    @State private var layoutError: String?
    @State private var layoutTask: Task<Void, Never>?

    @State private var saving = false
    @State private var savedPath: String?
    @State private var saveError: String?
    @State private var saveTask: Task<Void, Never>?
    @State private var justCopied = false

    private var L: Language { model.language }
    private var preset: PrintFigurePreset? { presets.first { $0.key == presetKey } }

    var body: some View {
        VStack(spacing: 0) {
            headerBar
            Rule()
            HStack(spacing: 0) {
                VStack(spacing: 0) {
                    ScrollView {
                        controls.frame(width: 392 - 24, alignment: .leading).padding(12)
                    }
                    Rule()
                    footerActions.padding(12).background(Theme.sidebar)
                }
                .frame(width: 392)
                .background(Theme.sidebar.opacity(0.65))

                Rectangle().fill(Theme.hairline).frame(width: 1)

                VStack(spacing: 0) {
                    previewHeader
                    Rule()
                    previewCanvas
                    Rule()
                    findingsPane
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Theme.canvas)
            }
        }
        .frame(width: 1120, height: 760)
        .foregroundStyle(Theme.text)
        .tint(Theme.accent)
        .task {
            selectedKind = model.availableFigureKinds.contains(initialKind)
                ? initialKind
                : (model.availableFigureKinds.first ?? initialKind)
            presetKey = model.figurePreset.isEmpty ? "elsevier" : model.figurePreset
            await loadPresets()
            if preset != nil { layOut() }
        }
        .onDisappear {
            layoutTask?.cancel()
            saveTask?.cancel()
        }
    }

    // MARK: Header

    private var headerBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "printer").font(.system(size: 14, weight: .semibold)).foregroundStyle(Theme.accent)
            Text(L.text("Figure for Print", "出版级图件排版")).font(.headline)

            if !model.availableFigureKinds.isEmpty {
                Picker(L.text("Figure", "图件"), selection: $selectedKind) {
                    ForEach(model.availableFigureKinds, id: \.self) { k in
                        Text(model.figureKindLabel(k)).tag(k)
                    }
                }
                .pickerStyle(.menu).labelsHidden().controlSize(.small).frame(maxWidth: 230, alignment: .leading)
                .onChange(of: selectedKind) { _, _ in
                    if preset != nil { layOut() }
                }
            }

            if let table = model.table {
                Text((table.source as NSString).lastPathComponent)
                    .font(.caption.monospaced()).foregroundStyle(Theme.mutedText)
                    .lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            Button(L.text("Close", "关闭")) { dismiss() }.keyboardShortcut(.cancelAction)
        }
        .padding(.horizontal, 14).padding(.vertical, 10)
        .background(Theme.card)
    }

    // MARK: Left controls rail

    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let e = presetsError {
                Notice(L.text("Could not load journal guides", "无法读取期刊指南"), message: e, tone: .critical)
                Button(L.text("Try again", "重试")) { Task { await loadPresets(force: true) } }.controlSize(.small)
            }
            if presets.isEmpty && presetsError == nil {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(L.text("Loading journal guides…", "正在载入期刊制图指南…")).font(.callout).foregroundStyle(Theme.mutedText)
                }
            } else if let p = preset {
                guideCard(p)
                sizeCard(p)
                typographyCard
                styleCard
            }
        }
    }

    private func guideCard(_ p: PrintFigurePreset) -> some View {
        Card(L.text("Journal guide", "期刊指南")) {
            Picker(L.text("Journal", "期刊"), selection: $presetKey) {
                ForEach(presets) { Text($0.title).tag($0.key) }
            }
            .pickerStyle(.menu).labelsHidden().frame(maxWidth: .infinity, alignment: .leading)
            .onChange(of: presetKey) { _, _ in
                model.figurePreset = presetKey
                applyPresetDefaults()
            }
            if !p.source.isEmpty {
                Text(p.source).font(.caption2).foregroundStyle(Theme.mutedText)
                    .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
            if !p.notes.isEmpty {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(Array(p.notes.enumerated()), id: \.offset) { _, line in
                        Text("• " + line).font(.caption2).foregroundStyle(Theme.mutedText)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }.padding(.top, 2)
            }
        }
        .environment(\.workbenchDensity, .rail)
    }

    private func sizeCard(_ p: PrintFigurePreset) -> some View {
        Card(L.text("Print dimensions", "印刷尺寸")) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L.text("Column width", "期刊栏宽")).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                Picker(L.text("Column", "栏宽"), selection: $column) {
                    ForEach(p.columns, id: \.self) { c in
                        let w = p.widths[c].map { " — \(formatMM($0)) mm" } ?? ""
                        Text(PrintColumns.label(c, L) + w).tag(c)
                    }
                    Text(L.text("Custom width…", "自定义宽度…")).tag("custom")
                }
                .pickerStyle(.menu).labelsHidden().frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack(spacing: 10) {
                if column == "custom" {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(L.text("Width (mm)", "宽度 (mm)")).font(.caption2).foregroundStyle(Theme.mutedText)
                        TextField("140", text: $customWidthText).textFieldStyle(.roundedBorder).monospacedDigit().frame(width: 90)
                    }
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(L.text("Height (mm)", "高度 (mm)")).font(.caption2).foregroundStyle(Theme.mutedText)
                    TextField(L.text("auto", "按需"), text: $heightText).textFieldStyle(.roundedBorder).monospacedDigit().frame(width: 90)
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(L.text("Raster DPI", "栅格 DPI")).font(.caption2).foregroundStyle(Theme.mutedText)
                    Picker("DPI", selection: $dpi) {
                        Text("300 dpi").tag(300); Text("600 dpi").tag(600); Text("1200 dpi").tag(1200)
                    }
                    .pickerStyle(.menu).labelsHidden().frame(width: 104, alignment: .leading)
                }
            }
            Caption(L.text("PDF, EPS and SVG are editable vectors with TrueType fonts; DPI applies to TIFF and PNG.",
                           "PDF、EPS 与 SVG 为可编辑矢量文件（内嵌 Type-42 字体）；DPI 仅用于 TIFF 与 PNG。"), muted: true)
        }
        .environment(\.workbenchDensity, .rail)
    }

    private var typographyCard: some View {
        Card(L.text("Labels & typography", "标签与字号")) {
            HStack(spacing: 8) {
                Picker(L.text("Panel labels", "子图标签"), selection: $labelStyle) {
                    ForEach(printLabelStyles.indices, id: \.self) { i in
                        Text(L.text(printLabelStyles[i].en, printLabelStyles[i].zh)).tag(i)
                    }
                }
                .pickerStyle(.menu).labelsHidden().frame(maxWidth: .infinity, alignment: .leading)
                if printLabelStyles[labelStyle].style != nil {
                    ToggleChip(text: L.text("Bold", "粗体"), on: labelBold) { labelBold.toggle() }
                    TextField("a", text: $labelStart).textFieldStyle(.roundedBorder).frame(width: 34)
                        .onChange(of: labelStart) { _, t in
                            let clean = String(t.filter(\.isLetter).prefix(1))
                            if labelStart != clean { labelStart = clean }
                        }
                }
            }

            HStack(spacing: 8) {
                Text(L.text("Text scale", "字号倍数")).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                Slider(value: $textScale, in: 0.80...1.30, step: 0.05)
                Text(String(format: "%.2f×", textScale)).font(.caption.monospacedDigit()).foregroundStyle(Theme.text).frame(width: 38, alignment: .trailing)
            }

            Flow(spacing: 6) {
                ToggleChip(text: L.text("Chemical formulas (NO₂, PM₂.₅)", "化学式排版（NO₂、PM₂.₅）"), on: formulas) { formulas.toggle() }
                ToggleChip(text: L.text("Show titles", "显示图标题"), on: titles) { titles.toggle() }
            }
            if titles {
                TextField(L.text("Custom title (optional)", "自定义标题（留空用默认）"), text: $customTitle)
                    .textFieldStyle(.roundedBorder).font(.callout)
            }
        }
        .environment(\.workbenchDensity, .rail)
    }

    private var styleCard: some View {
        Card(L.text("Legend & lines", "图例与线条")) {
            HStack(spacing: 8) {
                Picker(L.text("Legend", "图例"), selection: $legendPlace) {
                    ForEach(printLegendPlaces, id: \.value) { p in
                        Text(L.text(p.en, p.zh)).tag(p.value)
                    }
                }
                .pickerStyle(.menu).labelsHidden().frame(maxWidth: .infinity, alignment: .leading)
                Stepper(L.text("\(legendColumns) col", "\(legendColumns) 列"), value: $legendColumns, in: 1...6)
                    .controlSize(.small).fixedSize()
            }
            HStack(spacing: 8) {
                Text(L.text("Line width", "线宽")).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                DecimalField(label: L.text("Line width", "线宽"), value: $lineWidth)
                Caption(L.text("pt (0 = guide)", "pt（0 按默认）"), muted: true)
            }
            HStack(spacing: 6) {
                Text(L.text("Frame", "图例框")).font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                Spacer(minLength: 4)
                Picker(L.text("Frame", "边框"), selection: $legendFrame) {
                    Text(L.text("Keep", "原样")).tag("keep")
                    Text(L.text("Box", "有框")).tag("on")
                    Text(L.text("None", "无框")).tag("off")
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize()
            }
        }
        .environment(\.workbenchDensity, .rail)
    }

    // MARK: Footer actions

    private var footerActions: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let staleNote {
                HStack(spacing: 5) {
                    Image(systemName: "info.circle.fill").foregroundStyle(Theme.warning).font(.caption)
                    Text(staleNote).font(.caption2).foregroundStyle(Theme.warning)
                }
            }
            HStack(spacing: 8) {
                Button {
                    layOut()
                } label: {
                    Label(L.text("Lay it out", "排版预览"), systemImage: "arrow.triangle.2.circlepath")
                }
                .prominent()
                .disabled(!canLayOut)

                if layingOut { ProgressView().controlSize(.small) }
                Spacer(minLength: 4)

                Button {
                    savePublicationFile()
                } label: {
                    Label(L.text("Export…", "导出出版图…"), systemImage: "square.and.arrow.up")
                }
                .disabled(plan == nil || layingOut || saving)

                if saving { ProgressView().controlSize(.small) }
            }

            if let e = saveError {
                Text(e).font(.caption2).foregroundStyle(Theme.critical).fixedSize(horizontal: false, vertical: true)
            }
            if let path = savedPath {
                HStack(spacing: 6) {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.good).font(.caption)
                    Text((path as NSString).lastPathComponent).font(.caption.monospaced()).lineLimit(1).truncationMode(.middle).help(path)
                    Spacer(minLength: 4)
                    Button(L.text("Open", "打开")) { NSWorkspace.shared.open(URL(fileURLWithPath: path)) }.controlSize(.mini)
                    Button(L.text("Finder", "访达")) { revealInFinder(path) }.controlSize(.mini)
                }
                .padding(.horizontal, 8).padding(.vertical, 5)
                .background(Theme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
            }
        }
    }

    // MARK: Right preview + preflight

    private var previewHeader: some View {
        HStack(spacing: 10) {
            if let s = shown, let w = s.widthMM {
                let hPart = s.heightMM.map { " × \(formatMM($0))" } ?? ""
                HStack(spacing: 6) {
                    Text("\(formatMM(w))\(hPart) mm").font(.callout.weight(.semibold).monospacedDigit())
                    Text("·").foregroundStyle(.tertiary)
                    Text(s.presetTitle).font(.caption.weight(.medium)).foregroundStyle(Theme.mutedText)
                    if let c = s.column {
                        Text(PrintColumns.label(c, L)).font(.caption).foregroundStyle(Theme.mutedText)
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .background(Theme.inset, in: Capsule())
                    }
                }
            } else {
                Text(L.text("Print proof preview", "出版样张预览")).font(.callout.weight(.medium)).foregroundStyle(Theme.mutedText)
            }
            Spacer(minLength: 8)
            Picker(L.text("Zoom", "缩放"), selection: $zoomMode) {
                Text(L.text("Fit", "适应")).tag("fit")
                Text("100%").tag("100")
                Text("150%").tag("150")
            }
            .pickerStyle(.segmented).labelsHidden().controlSize(.small).frame(width: 158)

            Button {
                copyPreviewPNG()
            } label: {
                Image(systemName: justCopied ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11))
                    .foregroundStyle(justCopied ? Theme.good : Theme.mutedText)
                    .frame(width: 24, height: 22)
                    .background(Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
            }
            .buttonStyle(.plain)
            .disabled(shown?.dataURL == nil)
            .help(L.text("Copy publication proof image", "复制出版样张图片"))
        }
        .padding(.horizontal, 14).padding(.vertical, 8)
        .background(Theme.card)
    }

    private var previewCanvas: some View {
        ZStack {
            Theme.inset.opacity(0.85)
            if let e = layoutError {
                Notice(L.text("Layout failed", "排版失败"), message: e, tone: .critical).padding(20)
            } else if let s = shown, let url = s.dataURL, let nsImage = DataURLImage.decode(url) {
                if zoomMode == "fit" {
                    Image(nsImage: nsImage)
                        .resizable()
                        .interpolation(.high)
                        .aspectRatio(contentMode: .fit)
                        .padding(14)
                        .background(Color.white, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                        .shadow(color: .black.opacity(0.14), radius: 10, y: 3)
                        .padding(18)
                } else {
                    let scale: CGFloat = zoomMode == "150" ? 1.5 : 1.0
                    ScrollView([.horizontal, .vertical]) {
                        Image(nsImage: nsImage)
                            .resizable()
                            .interpolation(.high)
                            .frame(width: nsImage.size.width * 0.5 * scale, height: nsImage.size.height * 0.5 * scale)
                            .padding(14)
                            .background(Color.white, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                            .shadow(color: .black.opacity(0.14), radius: 10, y: 3)
                            .padding(24)
                    }
                }
            } else if layingOut {
                VStack(spacing: 8) {
                    ProgressView()
                    Text(L.text("Rendering publication proof…", "正在按期刊规范排版…")).font(.callout).foregroundStyle(Theme.mutedText)
                }
            } else {
                VStack(spacing: 6) {
                    Image(systemName: "doc.richtext").font(.title2).foregroundStyle(Theme.mutedText)
                    Text(L.text("Press “Lay it out” to render at the journal's print size.", "点击“排版预览”以按期刊印刷尺寸渲染样张。"))
                        .font(.callout).foregroundStyle(Theme.mutedText)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var findingsPane: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L.text("Journal preflight checks", "期刊指南预检")).font(.callout.weight(.semibold))
                Spacer()
                if let fs = shown?.findings, !fs.isEmpty {
                    let missed = fs.filter { !$0.ok }.count
                    Text(missed == 0
                         ? L.text("\(fs.count) checks — all met", "\(fs.count) 项检查，全部通过")
                         : L.text("\(fs.count) checks · \(missed) to review", "\(fs.count) 项检查 · \(missed) 项需查看"))
                        .font(.caption.weight(.medium))
                        .foregroundStyle(missed == 0 ? Theme.good : Theme.warning)
                }
            }
            if let fs = shown?.findings, !fs.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(fs) { f in
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: f.ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                                    .font(.caption)
                                    .foregroundStyle(f.ok ? Theme.good : Theme.warning)
                                    .padding(.top, 1)
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(PrintFindingNames.label(f.about, L)).font(.caption.weight(.semibold))
                                    Text(f.said).font(.caption).foregroundStyle(Theme.mutedText).fixedSize(horizontal: false, vertical: true)
                                }
                                Spacer(minLength: 0)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                Text(L.text("Checks verify print width, height, minimum font size, sub/superscripts, typeface and tick overlap.",
                            "预检将核查印刷宽高、最小字号、上下标字号、字体族以及刻度标签是否重叠。"))
                    .font(.caption).foregroundStyle(Theme.mutedText)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .frame(height: 186)
        .background(Theme.card)
    }

    // MARK: Form plan & engine calls

    private var formPlan: PrintPlan? {
        guard let p = preset, !selectedKind.isEmpty else { return nil }
        let customW = column == "custom" ? Double(customWidthText.replacingOccurrences(of: ",", with: ".")) : nil
        let h = Double(heightText.replacingOccurrences(of: ",", with: "."))
        return PrintPlan(
            kind: selectedKind, preset: p.key, column: column,
            widthMM: customW, heightMM: h,
            labels: printLabelStyles[labelStyle].style,
            labelBold: labelBold,
            labelStart: labelStart.isEmpty ? "a" : labelStart,
            formulas: formulas, titles: titles, customTitle: customTitle,
            textScale: (textScale * 100).rounded() / 100,
            legend: legendPlace, legendColumns: legendColumns, legendFrame: legendFrame,
            lineWidth: lineWidth, dpi: dpi
        )
    }

    private var staleNote: String? {
        guard let plan, plan != formPlan else { return nil }
        return L.text("Settings changed — press “Lay it out” to refresh before exporting.",
                      "参数已改动——导出前请先点击“排版预览”更新样张。")
    }

    private var canLayOut: Bool { preset != nil && !selectedKind.isEmpty && !layingOut && !saving }

    private func loadPresets(force: Bool = false) async {
        if !force, !presets.isEmpty { return }
        presetsError = nil
        do {
            let raw = try await model.callBridge("print_presets")
            let loaded = raw.arr("presets").compactMap(PrintFigurePreset.init)
            presets = loaded
            if !presets.contains(where: { $0.key == presetKey }) {
                presetKey = presets.first?.key ?? "elsevier"
            }
            applyPresetDefaults()
        } catch {
            presetsError = error.localizedDescription
        }
    }

    private func applyPresetDefaults() {
        guard let p = preset else { return }
        if column != "custom" && !p.columns.contains(column) {
            column = p.columns.last ?? p.columns.first ?? ""
        }
        if let lbl = p.label, let idx = printLabelStyles.firstIndex(where: { $0.style == lbl }) {
            labelStyle = idx
        }
        labelBold = p.labelBold
        dpi = p.dpi
    }

    private func rpcPayload(for chosen: PrintPlan, out: String?) -> [String: JSONValue]? {
        guard var p = model.printFigureBaseParams(for: chosen.kind) else { return nil }
        p["preset"] = .string(chosen.preset)
        if chosen.column == "custom", let w = chosen.widthMM, w > 0 {
            p["width_mm"] = .double(w)
        } else if !chosen.column.isEmpty, chosen.column != "custom" {
            p["column"] = .string(chosen.column)
        }
        if let h = chosen.heightMM, h > 0 { p["height_mm"] = .double(h) }
        if let l = chosen.labels {
            p["labels"] = .string(l)
            p["label_bold"] = .bool(chosen.labelBold)
            p["label_start"] = .string(chosen.labelStart)
        }
        p["formulas"] = .bool(chosen.formulas)
        p["title"] = .bool(chosen.titles)
        if chosen.titles, !chosen.customTitle.trimmingCharacters(in: .whitespaces).isEmpty {
            p["custom_title"] = .string(chosen.customTitle.trimmingCharacters(in: .whitespaces))
        }
        if abs(chosen.textScale - 1.0) > 1e-6 { p["text_scale"] = .double(chosen.textScale) }
        if chosen.legend != "keep" {
            p["legend"] = .string(chosen.legend)
            p["legend_columns"] = .int(chosen.legendColumns)
        }
        if chosen.legendFrame != "keep" { p["legend_frame"] = .string(chosen.legendFrame) }
        if chosen.lineWidth > 0 { p["line_width"] = .double(chosen.lineWidth) }
        p["preview_dpi"] = .int(170)
        if let out {
            p["out"] = .string(out)
            p["dpi"] = .int(chosen.dpi)
        }
        return p
    }

    private func layOut() {
        guard let chosen = formPlan, let params = rpcPayload(for: chosen, out: nil) else {
            layoutError = L.text("This figure's input file is not available yet.", "该图件所需的结果或数据文件尚未就绪。")
            return
        }
        layoutTask?.cancel()
        layoutError = nil; saveError = nil; savedPath = nil
        layingOut = true
        layoutTask = Task {
            defer { if !Task.isCancelled { layingOut = false } }
            do {
                let raw = try await model.callBridge("print_figure", params)
                guard !Task.isCancelled else { return }
                shown = PrintFigurePreview(raw)
                plan = chosen
                layoutError = nil
            } catch {
                guard !Task.isCancelled else { return }
                layoutError = error.localizedDescription
                shown = nil
                plan = nil
            }
        }
    }

    private func savePublicationFile() {
        guard let chosen = plan, let p = preset else { return }
        let types = p.formats.compactMap { UTType(filenameExtension: $0) }
        let defaultExt = p.formats.contains("pdf") ? "pdf" : (p.formats.first ?? "pdf")
        let panel = NSSavePanel()
        panel.allowedContentTypes = types.isEmpty ? [.pdf] : types
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = "normet_\(chosen.kind)_\(chosen.preset).\(defaultExt)"
        panel.message = L.text(
            "Accepted formats for \(p.title): \(p.formats.map { $0.uppercased() }.joined(separator: ", ")).",
            "\(p.title) 推荐格式：\(p.formats.map { $0.uppercased() }.joined(separator: "、"))。"
        )
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let rawPath = url.path
        let target = (rawPath as NSString).pathExtension.isEmpty ? (rawPath + "." + defaultExt) : rawPath
        guard let params = rpcPayload(for: chosen, out: target) else { return }

        saveTask?.cancel()
        saveError = nil; savedPath = nil
        saving = true
        saveTask = Task {
            defer { if !Task.isCancelled { saving = false } }
            do {
                let raw = try await model.callBridge("print_figure", params)
                guard !Task.isCancelled else { return }
                let preview = PrintFigurePreview(raw)
                savedPath = preview.out ?? target
                model.figurePath = savedPath
                saveError = nil
            } catch {
                guard !Task.isCancelled else { return }
                saveError = error.localizedDescription
            }
        }
    }

    private func copyPreviewPNG() {
        guard let url = shown?.dataURL, let img = DataURLImage.decode(url) else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.writeObjects([img])
        justCopied = true
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            justCopied = false
        }
    }
}

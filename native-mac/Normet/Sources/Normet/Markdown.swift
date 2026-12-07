import AppKit
import SwiftUI

/// Typography shared by the AI assistant's transcript, cards, and composer.
///
/// On macOS the system UI face (SF Pro) falls back to PingFang SC for Simplified Chinese,
/// whose cap height (11.2 pt at 13 pt) and ascender (13.8 pt) run noticeably larger than
/// SF Pro's Latin metrics (cap height 9.2 pt, ascender 12.6 pt), making mixed Chinese and
/// English text read unbalanced. Cascading Hiragino Sans GB first (cap height 10.0 pt,
/// ascender 11.4 pt) matches the sibling native apps' assistant typography, so CJK glyphs
/// sit cleanly beside Latin text at the same point size without line jumps.
enum AssistantTypography {
    private static let hasHiraginoRegular = NSFont(name: "HiraginoSansGB-W3", size: 13) != nil
    private static let hasHiraginoBold = NSFont(name: "HiraginoSansGB-W6", size: 13) != nil

    static func bodyNSFont(size: CGFloat, weight: NSFont.Weight = .regular) -> NSFont {
        let base = NSFont.systemFont(ofSize: size, weight: weight)
        let isBold = weight.rawValue >= NSFont.Weight.medium.rawValue
        let cjkName: String? = isBold
            ? (hasHiraginoBold ? "HiraginoSansGB-W6" : (hasHiraginoRegular ? "HiraginoSansGB-W3" : nil))
            : (hasHiraginoRegular ? "HiraginoSansGB-W3" : nil)
        guard let cjkName else { return base }
        let cjkDesc = NSFontDescriptor(fontAttributes: [.name: cjkName, .size: size])
        let desc = base.fontDescriptor.addingAttributes([.cascadeList: [cjkDesc]])
        return NSFont(descriptor: desc, size: size) ?? base
    }

    static func monoNSFont(size: CGFloat, weight: NSFont.Weight = .regular) -> NSFont {
        let base = NSFont.monospacedSystemFont(ofSize: size, weight: weight)
        guard hasHiraginoRegular else { return base }
        let cjkDesc = NSFontDescriptor(fontAttributes: [.name: "HiraginoSansGB-W3", .size: size])
        let desc = base.fontDescriptor.addingAttributes([.cascadeList: [cjkDesc]])
        return NSFont(descriptor: desc, size: size) ?? base
    }

    static func bodyFont(size: CGFloat, weight: NSFont.Weight = .regular) -> Font {
        Font(bodyNSFont(size: size, weight: weight))
    }

    static func monoFont(size: CGFloat, weight: NSFont.Weight = .regular) -> Font {
        Font(monoNSFont(size: size, weight: weight))
    }
}

/// Markdown that keeps up with a streaming answer without reparsing on every token:
/// text is coalesced at 85 ms while the turn runs, and snapped to the final text
/// synchronously the moment streaming ends, so no trailing characters are lost.
struct StreamingMarkdownText: View {
    let text: String
    let isStreaming: Bool
    var zoom: Double = 0
    /// Accepted so callers can pass the find bar's query; this renderer does not
    /// paint a highlight (the message is scrolled to instead).
    var highlightQuery: String = ""

    @State private var shownText: String = ""
    @State private var pendingFlush: Task<Void, Never>?

    var body: some View {
        MarkdownText(
            text: isStreaming ? (shownText.isEmpty ? text : shownText) : text,
            zoom: zoom
        )
        .onAppear { shownText = text }
        .onChange(of: text) { _, latest in
            guard isStreaming else {
                pendingFlush?.cancel()
                pendingFlush = nil
                shownText = latest
                return
            }
            if shownText.isEmpty || latest.count < shownText.count {
                shownText = latest
                return
            }
            if pendingFlush == nil {
                pendingFlush = Task { @MainActor in
                    try? await Task.sleep(nanoseconds: 85_000_000)
                    guard !Task.isCancelled else { return }
                    shownText = text
                    pendingFlush = nil
                }
            }
        }
        .onChange(of: isStreaming) { _, active in
            if !active {
                pendingFlush?.cancel()
                pendingFlush = nil
                shownText = text
            }
        }
        .onDisappear {
            pendingFlush?.cancel()
            pendingFlush = nil
        }
    }
}

/// The assistant answers in Markdown; a chat bubble that shows its `**bold**` runs as
/// stars and its lists as one paragraph reads as a log rather than an answer. This
/// renders the small subset a written analysis actually uses -- paragraphs, bullets and
/// numbered lists, fenced code, headings, tables, inline emphasis, code, and inline TeX
/// math (`$k = 4$`, `$\to$`, `$\pm$`) -- with real SwiftUI text so it selects and
/// scales with the system font, and no web view.
struct MarkdownText: View {
    let text: String
    var zoom: Double = 0

    init(text: String, zoom: Double = 0) {
        self.text = text
        self.zoom = zoom
    }

    /// The initializer the other panels expect: `MarkdownText("…")`.
    init(_ text: String) {
        self.init(text: text)
    }

    private var bodySize: CGFloat { max(9, 13 + CGFloat(zoom)) }
    private var codeSize: CGFloat { max(8, 11.5 + CGFloat(zoom)) }
    // Headings read as bold/semibold body text, never oversized web h1s.
    private var subheadSize: CGFloat { bodySize }
    private var headSize: CGFloat { bodySize + 0.5 }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            ForEach(Array(Self.blocks(of: text).enumerated()), id: \.offset) { _, block in
                view(for: block)
            }
        }
        .font(AssistantTypography.bodyFont(size: bodySize))
        .lineSpacing(3)
        .textSelection(.enabled)
    }

    // MARK: - Blocks

    enum Block {
        case paragraph(String)
        case bullet([String])
        case numbered([(String, Int)])
        case code(String, language: String?)
        case heading(String, level: Int)
        case table(header: [String], rows: [[String]], aligns: [TextAlignment])
        case rule
    }

    /// Split Markdown into the blocks the renderer knows. Fenced code is kept verbatim;
    /// a list runs until a line that is neither an item nor indented.
    nonisolated static func blocks(of text: String) -> [Block] {
        var out: [Block] = []
        let lines = text.replacingOccurrences(of: "\r\n", with: "\n").split(
            separator: "\n", omittingEmptySubsequences: false).map(String.init)
        var paragraph: [String] = []

        func flushParagraph() {
            let joined = paragraph.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !joined.isEmpty { out.append(.paragraph(joined)) }
            paragraph = []
        }

        var i = 0
        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            if trimmed.hasPrefix("```") {
                flushParagraph()
                let language = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var body: [String] = []
                i += 1
                while i < lines.count, !lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("```") {
                    body.append(lines[i]); i += 1
                }
                out.append(.code(body.joined(separator: "\n"),
                                 language: language.isEmpty ? nil : language))
                i += 1
                continue
            }

            if let heading = headingLevel(trimmed) {
                flushParagraph()
                out.append(.heading(String(trimmed.dropFirst(heading)).trimmingCharacters(in: .whitespaces),
                                    level: heading))
                i += 1
                continue
            }

            if trimmed == "---" || trimmed == "***" {
                flushParagraph()
                out.append(.rule)
                i += 1
                continue
            }

            // A GitHub-flavoured table: a row of cells over a delimiter row, then its
            // body. Every answer that compares predictor stages writes one, and as plain
            // text its pipes and columns read as a wall.
            if let (table, next) = tableBlock(lines, from: i) {
                flushParagraph()
                out.append(table)
                i = next
                continue
            }

            if let item = bulletItem(trimmed) {
                flushParagraph()
                var items = [item]
                i += 1
                while i < lines.count, let next = bulletItem(lines[i].trimmingCharacters(in: .whitespaces)) {
                    items.append(next); i += 1
                }
                out.append(.bullet(items))
                continue
            }

            if let (number, item) = numberedItem(trimmed) {
                flushParagraph()
                var items = [(item, number)]
                i += 1
                while i < lines.count,
                      let next = numberedItem(lines[i].trimmingCharacters(in: .whitespaces)) {
                    items.append((next.1, next.0)); i += 1
                }
                out.append(.numbered(items))
                continue
            }

            if trimmed.isEmpty {
                flushParagraph()
                i += 1
                continue
            }

            paragraph.append(line)
            i += 1
        }
        flushParagraph()
        return out
    }

    private nonisolated static func headingLevel(_ line: String) -> Int? {
        let hashes = line.prefix { $0 == "#" }.count
        guard (1...6).contains(hashes), line.dropFirst(hashes).hasPrefix(" ") else { return nil }
        return hashes
    }

    private nonisolated static func bulletItem(_ line: String) -> String? {
        for marker in ["- ", "* ", "• "] where line.hasPrefix(marker) {
            return String(line.dropFirst(marker.count))
        }
        return nil
    }

    private nonisolated static func numberedItem(_ line: String) -> (Int, String)? {
        let digits = line.prefix { $0.isNumber }
        guard !digits.isEmpty, let n = Int(digits) else { return nil }
        let rest = line.dropFirst(digits.count)
        guard rest.hasPrefix(". ") || rest.hasPrefix(") ") else { return nil }
        return (n, String(rest.dropFirst(2)))
    }

    // MARK: - Tables

    /// A table at `start`, and the index after it: a header row, the delimiter row
    /// that fixes each column's alignment, and body rows until a blank or a line that
    /// is not a row. Header and delimiter must have the same number of cells, as in
    /// GitHub's Markdown; anything less is left to the paragraph.
    nonisolated static func tableBlock(_ lines: [String], from start: Int) -> (Block, Int)? {
        guard start + 1 < lines.count else { return nil }
        let headerLine = lines[start].trimmingCharacters(in: .whitespaces)
        guard headerLine.contains("|"), let header = tableCells(headerLine) else { return nil }
        guard let aligns = columnAlignments(lines[start + 1].trimmingCharacters(in: .whitespaces)),
              !header.isEmpty, header.count == aligns.count else { return nil }
        var rows: [[String]] = []
        var i = start + 2
        while i < lines.count {
            let trimmed = lines[i].trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty, let cells = tableCells(trimmed), !cells.isEmpty else { break }
            // GitHub pads a short row and drops a long one's extra cells.
            var row = Array(cells.prefix(header.count))
            if row.count < header.count {
                row += Array(repeating: "", count: header.count - row.count)
            }
            rows.append(row)
            i += 1
        }
        return (.table(header: header, rows: rows, aligns: aligns), i)
    }

    /// The cells of one row: outer pipes are dropped, cells trimmed, and a `\|` kept
    /// as the pipe the cell shows.
    nonisolated static func tableCells(_ line: String) -> [String]? {
        let core = line.trimmingCharacters(in: .whitespaces)
        guard core.contains("|") else { return nil }
        var parts = core.replacingOccurrences(of: "\\|", with: "\u{0}")
            .components(separatedBy: "|")
        if core.hasPrefix("|") { parts.removeFirst() }
        if core.hasSuffix("|") { parts.removeLast() }
        return parts.map {
            $0.replacingOccurrences(of: "\u{0}", with: "|")
                .trimmingCharacters(in: .whitespaces)
        }
    }

    /// Each column's alignment from the delimiter row (`:--`, `--:`, `:-:`, `---`).
    nonisolated static func columnAlignments(_ line: String) -> [TextAlignment]? {
        guard let cells = tableCells(line), !cells.isEmpty else { return nil }
        var out: [TextAlignment] = []
        for cell in cells {
            let left = cell.hasPrefix(":")
            let right = cell.hasSuffix(":")
            let dashes = cell.dropFirst(left ? 1 : 0).dropLast(right ? 1 : 0)
            guard !dashes.isEmpty, dashes.allSatisfy({ $0 == "-" }) else { return nil }
            if left && right {
                out.append(.center)
            } else if right {
                out.append(.trailing)
            } else {
                out.append(.leading)
            }
        }
        return out
    }

    // MARK: - Inline TeX math

    private static let texSymbols: [(String, String)] = [
        ("\\rightarrow", "→"),
        ("\\leftarrow", "←"),
        ("\\Rightarrow", "⇒"),
        ("\\approx", "≈"),
        ("\\lambda", "λ"),
        ("\\ldots", "…"),
        ("\\sigma", "σ"),
        ("\\alpha", "α"),
        ("\\gamma", "γ"),
        ("\\delta", "δ"),
        ("\\Delta", "Δ"),
        ("\\infty", "∞"),
        ("\\times", "×"),
        ("\\right", ""),
        ("\\cdots", "⋯"),
        ("\\quad", " "),
        ("\\dots", "…"),
        ("\\left", ""),
        ("\\cdot", "·"),
        ("\\beta", "β"),
        ("\\geq", "≥"),
        ("\\leq", "≤"),
        ("\\neq", "≠"),
        ("\\sim", "~"),
        ("\\chi", "χ"),
        ("\\rho", "ρ"),
        ("\\sum", "Σ"),
        ("\\to", "→"),
        ("\\ge", "≥"),
        ("\\le", "≤"),
        ("\\ne", "≠"),
        ("\\pm", "±"),
        ("\\mu", "μ"),
        ("\\circ", "°"),
        ("\\%", "%"),
        ("\\,", " "),
        ("\\;", " "),
    ]

    private static let mathRegex = try! NSRegularExpression(
        pattern: #"\$\$(.+?)\$\$|(?<![A-Za-z0-9_$])\$(?=\S)([^$\n]*?\S)\$(?![A-Za-z0-9_$])"#,
        options: [.dotMatchesLineSeparators]
    )
    private static let codeSpanRegex = try! NSRegularExpression(pattern: #"`[^`\n]+`"#)
    private static let textWrapRegex = try! NSRegularExpression(
        pattern: #"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}"#
    )
    private static let fracRegex = try! NSRegularExpression(
        pattern: #"\\frac\{([^{}]*)\}\{([^{}]*)\}"#
    )
    private static let scriptRegex = try! NSRegularExpression(
        pattern: #"([_^])(?:\{([^{}]*)\}|([A-Za-z0-9+\-°]))"#
    )

    /// Convert inline TeX (`Q_{exp}`, `\to`, `\pm`, `\frac{a}{b}`, `R^2`) into a styled
    /// `AttributedString` with real baseline-shifted sub- and superscripts.
    static func mathAttributed(_ source: String, size: CGFloat = 13,
                               weight: NSFont.Weight = .regular) -> AttributedString {
        var s = source.trimmingCharacters(in: .whitespacesAndNewlines)
        func replaceSymbols(_ input: String) -> String {
            var res = input
            for (cmd, sym) in texSymbols {
                let escaped = NSRegularExpression.escapedPattern(for: cmd)
                if let rx = try? NSRegularExpression(pattern: escaped + #"(?![A-Za-z])"#) {
                    res = rx.stringByReplacingMatches(
                        in: res, range: NSRange(res.startIndex..., in: res),
                        withTemplate: NSRegularExpression.escapedTemplate(for: sym))
                }
            }
            return res
        }
        // Replace TeX commands before unwrapping \text{...} so `\mu\text{g/m}^3` does not
        // merge into `\mug/m^3`, then unwrap wrappers and pass once more for symbols inside them.
        s = replaceSymbols(s)
        for _ in 0..<2 {
            s = textWrapRegex.stringByReplacingMatches(
                in: s, range: NSRange(s.startIndex..., in: s), withTemplate: "$1")
            s = fracRegex.stringByReplacingMatches(
                in: s, range: NSRange(s.startIndex..., in: s), withTemplate: "$1/$2")
        }
        s = replaceSymbols(s)

        let baseFont = AssistantTypography.bodyFont(size: size, weight: weight)
        let scriptSize = max(7.5, size * 0.78)
        let scriptFont = AssistantTypography.bodyFont(size: scriptSize, weight: weight)
        let ns = s as NSString
        let matches = scriptRegex.matches(in: s, range: NSRange(location: 0, length: ns.length))

        var out = AttributedString()
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let plain = ns.substring(with: NSRange(location: cursor,
                                                       length: m.range.location - cursor))
                    .replacingOccurrences(of: "{", with: "")
                    .replacingOccurrences(of: "}", with: "")
                if !plain.isEmpty {
                    var seg = AttributedString(plain)
                    seg.font = baseFont
                    out.append(seg)
                }
            }
            let op = ns.substring(with: m.range(at: 1))
            let bodyRange = m.range(at: 2).location != NSNotFound ? m.range(at: 2) : m.range(at: 3)
            let content = ns.substring(with: bodyRange)
                .replacingOccurrences(of: "{", with: "")
                .replacingOccurrences(of: "}", with: "")
            if !content.isEmpty {
                var seg = AttributedString(content)
                seg.font = scriptFont
                seg.baselineOffset = (op == "_") ? -size * 0.16 : size * 0.28
                out.append(seg)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            let tail = ns.substring(from: cursor)
                .replacingOccurrences(of: "{", with: "")
                .replacingOccurrences(of: "}", with: "")
            if !tail.isEmpty {
                var seg = AttributedString(tail)
                seg.font = baseFont
                out.append(seg)
            }
        }
        return out
    }

    // MARK: - Rendering

    @ViewBuilder
    private func view(for block: Block) -> some View {
        switch block {
        case .paragraph(let text):
            Text(Self.inline(text, bodySize: bodySize, codeSize: codeSize))
                .fixedSize(horizontal: false, vertical: true)
        case .bullet(let items):
            VStack(alignment: .leading, spacing: 3.5) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("•").foregroundStyle(.secondary)
                        Text(Self.inline(item, bodySize: bodySize, codeSize: codeSize))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        case .numbered(let items):
            VStack(alignment: .leading, spacing: 3.5) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(item.1).").foregroundStyle(.secondary).monospacedDigit()
                        Text(Self.inline(item.0, bodySize: bodySize, codeSize: codeSize))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        case .code(let code, let language):
            VStack(alignment: .leading, spacing: 0) {
                if let language {
                    Text(language).font(.caption2).foregroundStyle(.tertiary)
                        .padding(.horizontal, 8).padding(.top, 4)
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    Text(code)
                        .font(AssistantTypography.monoFont(size: codeSize))
                        .padding(8)
                        .textSelection(.enabled)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: Theme.controlRadius))
        case .heading(let text, let level):
            Text(Self.inline(text, bodySize: level <= 2 ? headSize : subheadSize,
                             codeSize: codeSize, baseWeight: .semibold))
                .padding(.top, 3)
        case .table(let header, let rows, let aligns):
            // The assistant's column narrows to 320 pt, and a comparison of stages is
            // wider than that: cells keep their natural width and the table scrolls
            // sideways rather than wrapping mid-number.
            ScrollView(.horizontal, showsIndicators: true) {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 5) {
                    GridRow {
                        ForEach(header.indices, id: \.self) { column in
                            Text(Self.inline(header[column], bodySize: subheadSize,
                                             codeSize: codeSize, baseWeight: .semibold))
                                .fixedSize(horizontal: true, vertical: false)
                                .gridColumnAlignment(Self.axis(aligns[column]))
                        }
                    }
                    Divider().gridCellColumns(max(1, header.count))
                    ForEach(rows.indices, id: \.self) { row in
                        GridRow {
                            ForEach(header.indices, id: \.self) { column in
                                Text(Self.inline(rows[row][column], bodySize: bodySize,
                                                 codeSize: codeSize))
                                    .fixedSize(horizontal: true, vertical: false)
                                    .gridColumnAlignment(Self.axis(aligns[column]))
                            }
                        }
                    }
                }
                .padding(8)
            }
            .background(Theme.inset.opacity(0.7), in: RoundedRectangle(cornerRadius: 6))
        case .rule:
            Divider()
        }
    }

    private static func axis(_ alignment: TextAlignment) -> HorizontalAlignment {
        switch alignment {
        case .center: return .center
        case .trailing: return .trailing
        default: return .leading
        }
    }

    /// Extract inline `$...$` / `$$...$$` math outside backtick code spans into unique
    /// placeholders so Markdown parsing neither corrupts `_` subscripts nor touches code.
    private static func extractMath(_ text: String) -> (String, [String]) {
        guard text.contains("$") else { return (text, []) }
        let ns = text as NSString
        let full = NSRange(location: 0, length: ns.length)
        let codeRanges = codeSpanRegex.matches(in: text, range: full).map(\.range)
        let matches = mathRegex.matches(in: text, range: full)
        if matches.isEmpty { return (text, []) }

        var maths: [String] = []
        var rebuilt = ""
        var cursor = 0
        for m in matches {
            if codeRanges.contains(where: { NSIntersectionRange($0, m.range).length > 0 }) {
                continue
            }
            if m.range.location > cursor {
                rebuilt += ns.substring(with: NSRange(location: cursor,
                                                      length: m.range.location - cursor))
            }
            let innerRange = m.range(at: 1).location != NSNotFound ? m.range(at: 1) : m.range(at: 2)
            let expr = ns.substring(with: innerRange)
            let token = "NORMETMATH\(maths.count)X"
            maths.append(expr)
            rebuilt += token
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            rebuilt += ns.substring(from: cursor)
        }
        return (rebuilt, maths)
    }

    /// Inline emphasis, code, and TeX math as an `AttributedString` using CJK-balanced
    /// fonts; a run the parser cannot read is shown as written rather than dropped.
    static func inline(_ text: String, bodySize: CGFloat = 13, codeSize: CGFloat = 11.5,
                       baseWeight: NSFont.Weight = .regular) -> AttributedString {
        let (masked, maths) = extractMath(text)
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible)
        var attr = (try? AttributedString(markdown: masked, options: options))
            ?? AttributedString(masked)

        // Apply CJK-balanced fonts to every inline run (regular, bold, italic, code).
        let regularFont = AssistantTypography.bodyFont(size: bodySize, weight: baseWeight)
        let boldFont = AssistantTypography.bodyFont(size: bodySize, weight: .semibold)
        let monoFont = AssistantTypography.monoFont(size: codeSize)
        let codeBg = Color.primary.opacity(0.07)

        for run in attr.runs {
            let intent = run.inlinePresentationIntent ?? []
            if intent.contains(.code) {
                attr[run.range].font = monoFont
                attr[run.range].backgroundColor = codeBg
            } else if intent.contains(.stronglyEmphasized) {
                attr[run.range].font = boldFont
            } else if intent.contains(.emphasized) {
                let italicBase = NSFontManager.shared.convert(
                    AssistantTypography.bodyNSFont(size: bodySize, weight: baseWeight),
                    toHaveTrait: .italicFontMask)
                attr[run.range].font = Font(italicBase)
            } else {
                attr[run.range].font = regularFont
            }
        }

        // Substitute inline math placeholders with styled AttributedString math runs.
        for (idx, expr) in maths.enumerated() {
            let token = "NORMETMATH\(idx)X"
            if let range = attr.range(of: token) {
                let runWeight: NSFont.Weight = (attr[range].inlinePresentationIntent?.contains(.stronglyEmphasized) == true)
                    ? .semibold : baseWeight
                let rendered = mathAttributed(expr, size: bodySize, weight: runWeight)
                attr.replaceSubrange(range, with: rendered)
            }
        }

        return attr
    }
}

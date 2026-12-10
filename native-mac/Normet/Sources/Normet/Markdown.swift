import AppKit
import SwiftUI

/// CJK-balanced typography shared by the assistant's transcript, cards, and composer.
enum AssistantTypography {
    private static let hasHiraginoRegular = NSFont(name: "HiraginoSansGB-W3", size: 13) != nil
    private static let hasHiraginoBold = NSFont(name: "HiraginoSansGB-W6", size: 13) != nil

    private static func cascade(_ base: NSFont, cjk: String?, size: CGFloat) -> NSFont {
        guard let cjk else { return base }
        let desc = base.fontDescriptor.addingAttributes([.cascadeList: [NSFontDescriptor(fontAttributes: [.name: cjk, .size: size])]])
        return NSFont(descriptor: desc, size: size) ?? base
    }

    static func bodyNSFont(size: CGFloat, weight: NSFont.Weight = .regular) -> NSFont {
        let isBold = weight.rawValue >= NSFont.Weight.medium.rawValue
        let cjk = isBold ? (hasHiraginoBold ? "HiraginoSansGB-W6" : (hasHiraginoRegular ? "HiraginoSansGB-W3" : nil))
                         : (hasHiraginoRegular ? "HiraginoSansGB-W3" : nil)
        return cascade(NSFont.systemFont(ofSize: size, weight: weight), cjk: cjk, size: size)
    }

    static func monoNSFont(size: CGFloat, weight: NSFont.Weight = .regular) -> NSFont {
        cascade(NSFont.monospacedSystemFont(ofSize: size, weight: weight), cjk: hasHiraginoRegular ? "HiraginoSansGB-W3" : nil, size: size)
    }

    static func bodyFont(size: CGFloat, weight: NSFont.Weight = .regular) -> Font { Font(bodyNSFont(size: size, weight: weight)) }
    static func monoFont(size: CGFloat, weight: NSFont.Weight = .regular) -> Font { Font(monoNSFont(size: size, weight: weight)) }
}

/// Coalesces streaming Markdown reparsing at 85 ms and snaps synchronously when streaming ends.
struct StreamingMarkdownText: View {
    let text: String, isStreaming: Bool
    var zoom: Double = 0, highlightQuery = ""
    @State private var shownText = ""
    @State private var pendingFlush: Task<Void, Never>?

    private func flushNow(_ value: String) { pendingFlush?.cancel(); pendingFlush = nil; shownText = value }

    var body: some View {
        MarkdownText(text: isStreaming ? (shownText.isEmpty ? text : shownText) : text, zoom: zoom)
            .onAppear { shownText = text }
            .onChange(of: text) { _, latest in
                guard isStreaming else { flushNow(latest); return }
                if shownText.isEmpty || latest.count < shownText.count { shownText = latest; return }
                if pendingFlush == nil {
                    pendingFlush = Task { @MainActor in
                        try? await Task.sleep(nanoseconds: 85_000_000)
                        guard !Task.isCancelled else { return }
                        shownText = text; pendingFlush = nil
                    }
                }
            }
            .onChange(of: isStreaming) { _, active in if !active { flushNow(text) } }
            .onDisappear { pendingFlush?.cancel(); pendingFlush = nil }
    }
}

/// Renders Markdown blocks (paragraphs, lists, code, headings, GFM tables) and inline TeX math natively.
struct MarkdownText: View {
    let text: String
    var zoom: Double = 0

    init(text: String, zoom: Double = 0) { self.text = text; self.zoom = zoom }
    init(_ text: String) { self.init(text: text) }

    private var bodySize: CGFloat { max(9, 13 + CGFloat(zoom)) }
    private var codeSize: CGFloat { max(8, 11.5 + CGFloat(zoom)) }
    private var subheadSize: CGFloat { bodySize }
    private var headSize: CGFloat { bodySize + 0.5 }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            ForEach(Array(Self.blocks(of: text).enumerated()), id: \.offset) { view(for: $1) }
        }
        .font(AssistantTypography.bodyFont(size: bodySize)).lineSpacing(3).textSelection(.enabled)
    }

    // MARK: - Blocks

    enum Block {
        case paragraph(String), bullet([String]), numbered([(String, Int)]), code(String, language: String?)
        case heading(String, level: Int), table(header: [String], rows: [[String]], aligns: [TextAlignment]), rule
    }

    nonisolated static func blocks(of text: String) -> [Block] {
        var out: [Block] = [], paragraph: [String] = []
        let lines = text.replacingOccurrences(of: "\r\n", with: "\n").split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        func flush() {
            let joined = paragraph.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if !joined.isEmpty { out.append(.paragraph(joined)) }
            paragraph = []
        }
        var i = 0
        while i < lines.count {
            let line = lines[i], trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                flush()
                let lang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var body: [String] = []; i += 1
                while i < lines.count, !lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("```") { body.append(lines[i]); i += 1 }
                out.append(.code(body.joined(separator: "\n"), language: lang.isEmpty ? nil : lang)); i += 1
            } else if let h = headingLevel(trimmed) {
                flush(); out.append(.heading(String(trimmed.dropFirst(h)).trimmingCharacters(in: .whitespaces), level: h)); i += 1
            } else if trimmed == "---" || trimmed == "***" {
                flush(); out.append(.rule); i += 1
            } else if let (table, next) = tableBlock(lines, from: i) {
                flush(); out.append(table); i = next
            } else if let item = bulletItem(trimmed) {
                flush(); var items = [item]; i += 1
                while i < lines.count, let next = bulletItem(lines[i].trimmingCharacters(in: .whitespaces)) { items.append(next); i += 1 }
                out.append(.bullet(items))
            } else if let (n, item) = numberedItem(trimmed) {
                flush(); var items = [(item, n)]; i += 1
                while i < lines.count, let next = numberedItem(lines[i].trimmingCharacters(in: .whitespaces)) { items.append((next.1, next.0)); i += 1 }
                out.append(.numbered(items))
            } else if trimmed.isEmpty {
                flush(); i += 1
            } else {
                paragraph.append(line); i += 1
            }
        }
        flush()
        return out
    }

    private nonisolated static func headingLevel(_ line: String) -> Int? {
        let hashes = line.prefix { $0 == "#" }.count
        return (1...6).contains(hashes) && line.dropFirst(hashes).hasPrefix(" ") ? hashes : nil
    }
    private nonisolated static func bulletItem(_ line: String) -> String? {
        for m in ["- ", "* ", "• "] where line.hasPrefix(m) { return String(line.dropFirst(m.count)) }
        return nil
    }
    private nonisolated static func numberedItem(_ line: String) -> (Int, String)? {
        let digits = line.prefix { $0.isNumber }
        guard !digits.isEmpty, let n = Int(digits) else { return nil }
        let rest = line.dropFirst(digits.count)
        return (rest.hasPrefix(". ") || rest.hasPrefix(") ")) ? (n, String(rest.dropFirst(2))) : nil
    }

    // MARK: - Tables

    nonisolated static func tableBlock(_ lines: [String], from start: Int) -> (Block, Int)? {
        guard start + 1 < lines.count else { return nil }
        let headerLine = lines[start].trimmingCharacters(in: .whitespaces)
        guard headerLine.contains("|"), let header = tableCells(headerLine),
              let aligns = columnAlignments(lines[start + 1].trimmingCharacters(in: .whitespaces)),
              !header.isEmpty, header.count == aligns.count else { return nil }
        var rows: [[String]] = [], i = start + 2
        while i < lines.count {
            let trimmed = lines[i].trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty, let cells = tableCells(trimmed), !cells.isEmpty else { break }
            var row = Array(cells.prefix(header.count))
            if row.count < header.count { row += Array(repeating: "", count: header.count - row.count) }
            rows.append(row); i += 1
        }
        return (.table(header: header, rows: rows, aligns: aligns), i)
    }

    nonisolated static func tableCells(_ line: String) -> [String]? {
        let core = line.trimmingCharacters(in: .whitespaces)
        guard core.contains("|") else { return nil }
        var parts = core.replacingOccurrences(of: "\\|", with: "\u{0}").components(separatedBy: "|")
        if core.hasPrefix("|") { parts.removeFirst() }
        if core.hasSuffix("|") { parts.removeLast() }
        return parts.map { $0.replacingOccurrences(of: "\u{0}", with: "|").trimmingCharacters(in: .whitespaces) }
    }

    nonisolated static func columnAlignments(_ line: String) -> [TextAlignment]? {
        guard let cells = tableCells(line), !cells.isEmpty else { return nil }
        var out: [TextAlignment] = []
        for cell in cells {
            let left = cell.hasPrefix(":"), right = cell.hasSuffix(":")
            let dashes = cell.dropFirst(left ? 1 : 0).dropLast(right ? 1 : 0)
            guard !dashes.isEmpty, dashes.allSatisfy({ $0 == "-" }) else { return nil }
            out.append(left && right ? .center : (right ? .trailing : .leading))
        }
        return out
    }

    // MARK: - Inline TeX math

    private static let texSymbols: [(String, String)] = [
        ("\\rightarrow", "→"), ("\\leftarrow", "←"), ("\\Rightarrow", "⇒"), ("\\approx", "≈"), ("\\lambda", "λ"),
        ("\\ldots", "…"), ("\\sigma", "σ"), ("\\alpha", "α"), ("\\gamma", "γ"), ("\\delta", "δ"),
        ("\\Delta", "Δ"), ("\\infty", "∞"), ("\\times", "×"), ("\\right", ""), ("\\cdots", "⋯"),
        ("\\quad", " "), ("\\dots", "…"), ("\\left", ""), ("\\cdot", "·"), ("\\beta", "β"),
        ("\\geq", "≥"), ("\\leq", "≤"), ("\\neq", "≠"), ("\\sim", "~"), ("\\chi", "χ"),
        ("\\rho", "ρ"), ("\\sum", "Σ"), ("\\to", "→"), ("\\ge", "≥"), ("\\le", "≤"),
        ("\\ne", "≠"), ("\\pm", "±"), ("\\mu", "μ"), ("\\circ", "°"), ("\\%", "%"),
        ("\\,", " "), ("\\;", " "),
    ]
    private static let mathRegex = try! NSRegularExpression(pattern: #"\$\$(.+?)\$\$|(?<![A-Za-z0-9_$])\$(?=\S)([^$\n]*?\S)\$(?![A-Za-z0-9_$])"#, options: [.dotMatchesLineSeparators])
    private static let codeSpanRegex = try! NSRegularExpression(pattern: #"`[^`\n]+`"#)
    private static let textWrapRegex = try! NSRegularExpression(pattern: #"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}"#)
    private static let fracRegex = try! NSRegularExpression(pattern: #"\\frac\{([^{}]*)\}\{([^{}]*)\}"#)
    private static let scriptRegex = try! NSRegularExpression(pattern: #"([_^])(?:\{([^{}]*)\}|([A-Za-z0-9+\-°]))"#)

    static func mathAttributed(_ source: String, size: CGFloat = 13, weight: NSFont.Weight = .regular) -> AttributedString {
        func replaceSymbols(_ input: String) -> String {
            texSymbols.reduce(input) { res, pair in
                let pat = NSRegularExpression.escapedPattern(for: pair.0) + #"(?![A-Za-z])"#
                guard let rx = try? NSRegularExpression(pattern: pat) else { return res }
                return rx.stringByReplacingMatches(in: res, range: NSRange(res.startIndex..., in: res),
                                                   withTemplate: NSRegularExpression.escapedTemplate(for: pair.1))
            }
        }
        var s = replaceSymbols(source.trimmingCharacters(in: .whitespacesAndNewlines))
        for _ in 0..<2 {
            s = textWrapRegex.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: "$1")
            s = fracRegex.stringByReplacingMatches(in: s, range: NSRange(s.startIndex..., in: s), withTemplate: "$1/$2")
        }
        s = replaceSymbols(s)
        let baseFont = AssistantTypography.bodyFont(size: size, weight: weight)
        let scriptFont = AssistantTypography.bodyFont(size: max(7.5, size * 0.78), weight: weight)
        let ns = s as NSString
        func clean(_ str: String) -> String { str.replacingOccurrences(of: "{", with: "").replacingOccurrences(of: "}", with: "") }
        var out = AttributedString(), cursor = 0
        func appendPlain(_ raw: String) {
            let text = clean(raw)
            if !text.isEmpty { var seg = AttributedString(text); seg.font = baseFont; out.append(seg) }
        }
        for m in scriptRegex.matches(in: s, range: NSRange(location: 0, length: ns.length)) {
            if m.range.location > cursor { appendPlain(ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))) }
            let op = ns.substring(with: m.range(at: 1))
            let bodyRange = m.range(at: 2).location != NSNotFound ? m.range(at: 2) : m.range(at: 3)
            let content = clean(ns.substring(with: bodyRange))
            if !content.isEmpty {
                var seg = AttributedString(content); seg.font = scriptFont
                seg.baselineOffset = (op == "_") ? -size * 0.16 : size * 0.28
                out.append(seg)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length { appendPlain(ns.substring(from: cursor)) }
        return out
    }

    // MARK: - Rendering

    @ViewBuilder private func view(for block: Block) -> some View {
        switch block {
        case .paragraph(let text):
            Text(Self.inline(text, bodySize: bodySize, codeSize: codeSize)).fixedSize(horizontal: false, vertical: true)
        case .bullet(let items):
            VStack(alignment: .leading, spacing: 3.5) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("•").foregroundStyle(.secondary)
                        Text(Self.inline(item, bodySize: bodySize, codeSize: codeSize)).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        case .numbered(let items):
            VStack(alignment: .leading, spacing: 3.5) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(item.1).").foregroundStyle(.secondary).monospacedDigit()
                        Text(Self.inline(item.0, bodySize: bodySize, codeSize: codeSize)).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        case .code(let code, let language):
            VStack(alignment: .leading, spacing: 0) {
                if let language { Text(language).font(.caption2).foregroundStyle(.tertiary).padding(.horizontal, 8).padding(.top, 4) }
                ScrollView(.horizontal, showsIndicators: false) {
                    Text(code).font(AssistantTypography.monoFont(size: codeSize)).padding(8).textSelection(.enabled)
                }
            }.frame(maxWidth: .infinity, alignment: .leading).background(Theme.inset, in: RoundedRectangle(cornerRadius: Theme.controlRadius))
        case .heading(let text, let level):
            Text(Self.inline(text, bodySize: level <= 2 ? headSize : subheadSize, codeSize: codeSize, baseWeight: .semibold)).padding(.top, 3)
        case .table(let header, let rows, let aligns):
            ScrollView(.horizontal, showsIndicators: true) {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 5) {
                    GridRow {
                        ForEach(header.indices, id: \.self) { col in
                            Text(Self.inline(header[col], bodySize: subheadSize, codeSize: codeSize, baseWeight: .semibold))
                                .fixedSize(horizontal: true, vertical: false).gridColumnAlignment(Self.axis(aligns[col]))
                        }
                    }
                    Divider().gridCellColumns(max(1, header.count))
                    ForEach(rows.indices, id: \.self) { row in
                        GridRow {
                            ForEach(header.indices, id: \.self) { col in
                                Text(Self.inline(rows[row][col], bodySize: bodySize, codeSize: codeSize))
                                    .fixedSize(horizontal: true, vertical: false).gridColumnAlignment(Self.axis(aligns[col]))
                            }
                        }
                    }
                }.padding(8)
            }.background(Theme.inset.opacity(0.7), in: RoundedRectangle(cornerRadius: 6))
        case .rule: Divider()
        }
    }

    private static func axis(_ alignment: TextAlignment) -> HorizontalAlignment {
        alignment == .center ? .center : (alignment == .trailing ? .trailing : .leading)
    }

    private static func extractMath(_ text: String) -> (String, [String]) {
        guard text.contains("$") else { return (text, []) }
        let ns = text as NSString, full = NSRange(location: 0, length: ns.length)
        let codeRanges = codeSpanRegex.matches(in: text, range: full).map(\.range)
        let matches = mathRegex.matches(in: text, range: full)
        if matches.isEmpty { return (text, []) }
        var maths: [String] = [], rebuilt = "", cursor = 0
        for m in matches where !codeRanges.contains(where: { NSIntersectionRange($0, m.range).length > 0 }) {
            if m.range.location > cursor { rebuilt += ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor)) }
            let innerRange = m.range(at: 1).location != NSNotFound ? m.range(at: 1) : m.range(at: 2)
            rebuilt += "NORMETMATH\(maths.count)X"; maths.append(ns.substring(with: innerRange))
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length { rebuilt += ns.substring(from: cursor) }
        return (rebuilt, maths)
    }

    static func inline(_ text: String, bodySize: CGFloat = 13, codeSize: CGFloat = 11.5, baseWeight: NSFont.Weight = .regular) -> AttributedString {
        let (masked, maths) = extractMath(text)
        let opts = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace, failurePolicy: .returnPartiallyParsedIfPossible)
        var attr = (try? AttributedString(markdown: masked, options: opts)) ?? AttributedString(masked)
        let regularFont = AssistantTypography.bodyFont(size: bodySize, weight: baseWeight)
        let boldFont = AssistantTypography.bodyFont(size: bodySize, weight: .semibold)
        let monoFont = AssistantTypography.monoFont(size: codeSize)
        let codeBg = Color.primary.opacity(0.07)
        for run in attr.runs {
            let intent = run.inlinePresentationIntent ?? []
            if intent.contains(.code) { attr[run.range].font = monoFont; attr[run.range].backgroundColor = codeBg }
            else if intent.contains(.stronglyEmphasized) { attr[run.range].font = boldFont }
            else if intent.contains(.emphasized) {
                attr[run.range].font = Font(NSFontManager.shared.convert(AssistantTypography.bodyNSFont(size: bodySize, weight: baseWeight), toHaveTrait: .italicFontMask))
            } else { attr[run.range].font = regularFont }
        }
        for (idx, expr) in maths.enumerated() {
            if let range = attr.range(of: "NORMETMATH\(idx)X") {
                let w: NSFont.Weight = attr[range].inlinePresentationIntent?.contains(.stronglyEmphasized) == true ? .semibold : baseWeight
                attr.replaceSubrange(range, with: mathAttributed(expr, size: bodySize, weight: w))
            }
        }
        return attr
    }
}

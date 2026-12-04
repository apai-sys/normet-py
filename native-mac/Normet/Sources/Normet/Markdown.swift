import SwiftUI

/// The assistant answers in Markdown; a chat bubble that shows its `**bold**` runs as
/// stars and its lists as one paragraph reads as a log rather than an answer. This
/// renders the small subset a written analysis actually uses -- paragraphs, bullets and
/// numbered lists, fenced code, headings, inline emphasis and code -- with real SwiftUI
/// text so it selects and scales with the system font, and no web view.
struct MarkdownText: View {
    let text: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(Self.blocks(of: text).enumerated()), id: \.offset) { _, block in
                view(for: block)
            }
        }
        .textSelection(.enabled)
    }

    // MARK: - Blocks

    enum Block {
        case paragraph(String)
        case bullet([String])
        case numbered([(String, Int)])
        case code(String, language: String?)
        case heading(String, level: Int)
        case rule
    }

    /// Split Markdown into the blocks the renderer knows. Fenced code is kept verbatim;
    /// a list runs until a line that is neither an item nor indented.
    static func blocks(of text: String) -> [Block] {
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

    private static func headingLevel(_ line: String) -> Int? {
        let hashes = line.prefix { $0 == "#" }.count
        guard (1...6).contains(hashes), line.dropFirst(hashes).hasPrefix(" ") else { return nil }
        return hashes
    }

    private static func bulletItem(_ line: String) -> String? {
        for marker in ["- ", "* ", "• "] where line.hasPrefix(marker) {
            return String(line.dropFirst(marker.count))
        }
        return nil
    }

    private static func numberedItem(_ line: String) -> (Int, String)? {
        let digits = line.prefix { $0.isNumber }
        guard !digits.isEmpty, let n = Int(digits) else { return nil }
        let rest = line.dropFirst(digits.count)
        guard rest.hasPrefix(". ") || rest.hasPrefix(") ") else { return nil }
        return (n, String(rest.dropFirst(2)))
    }

    // MARK: - Rendering

    @ViewBuilder
    private func view(for block: Block) -> some View {
        switch block {
        case .paragraph(let text):
            Text(Self.inline(text))
                .fixedSize(horizontal: false, vertical: true)
        case .bullet(let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("•").foregroundStyle(.secondary)
                        Text(Self.inline(item)).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        case .numbered(let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(item.1).").foregroundStyle(.secondary).monospacedDigit()
                        Text(Self.inline(item.0)).fixedSize(horizontal: false, vertical: true)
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
                        .font(.system(.caption, design: .monospaced))
                        .padding(8)
                        .textSelection(.enabled)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: Theme.controlRadius))
        case .heading(let text, let level):
            Text(Self.inline(text))
                .font(level <= 2 ? .headline : .subheadline.weight(.semibold))
                .padding(.top, 2)
        case .rule:
            Divider()
        }
    }

    /// Inline emphasis and code as an `AttributedString`; a run the parser cannot read is
    /// shown as written rather than dropped.
    static func inline(_ text: String) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible)
        return (try? AttributedString(markdown: text, options: options))
            ?? AttributedString(text)
    }
}

import AppKit
import SwiftUI

// MARK: - Shared chrome

extension View {
    /// A card surface in the transcript: the app's card colour, a hairline and a
    /// soft shadow, so the assistant's offers read as objects to act on.
    func assistantCard(radius: CGFloat = 10) -> some View {
        background(Theme.card, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(Theme.hairline, lineWidth: 0.75))
            .shadow(color: .black.opacity(0.04), radius: 2, y: 1)
    }

    func helpAndLabel(_ text: String) -> some View {
        help(text).accessibilityLabel(text)
    }
}

struct AssistantErrorBanner: View {
    let message: String

    var body: some View {
        Label(message, systemImage: "exclamationmark.triangle.fill")
            .font(.callout)
            .foregroundStyle(Theme.critical)
            .padding(9)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.critical.opacity(0.08),
                        in: RoundedRectangle(cornerRadius: 7, style: .continuous))
    }
}

/// A `data:image/png;base64,…` payload from the bridge, drawn without writing a file.
struct DataURLImage: View {
    @Environment(AppModel.self) private var app
    let dataURL: String

    static func decode(_ url: String) -> NSImage? {
        guard let comma = url.firstIndex(of: ",") else { return nil }
        let head = url[..<comma]
        guard head.contains(";base64") else { return nil }
        let body = String(url[url.index(after: comma)...])
        guard let data = Data(base64Encoded: body, options: .ignoreUnknownCharacters) else {
            return nil
        }
        return NSImage(data: data)
    }

    var body: some View {
        if let image = Self.decode(dataURL) {
            Image(nsImage: image)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .accessibilityLabel(app.language.text("Figure", "图像"))
        } else {
            Text(app.language.text("Figure", "图像"))
                .font(.caption)
                .foregroundStyle(Theme.mutedText)
                .padding(12)
        }
    }
}

// MARK: - Message row

struct AssistantMessageRow: View {
    @Environment(AppModel.self) private var app
    let message: ChatMessage
    let isStreaming: Bool
    var isLastAssistant: Bool = false
    let isActiveHit: Bool
    let highlightQuery: String
    let zoom: Double
    let onFind: () -> Void
    let onCopy: (String) -> Void
    var onRegenerate: (() -> Void)? = nil
    var onEditUser: (() -> Void)? = nil

    @State private var hovered = false
    @State private var justCopied = false

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }
    private var baseFontSize: CGFloat { max(9, 13 + CGFloat(zoom)) }

    var body: some View {
        if message.role == .divider {
            HStack(spacing: 8) {
                Rectangle().fill(Theme.hairline).frame(height: 0.75)
                Text(message.text)
                    .font(.system(size: 10.5))
                    .foregroundStyle(Theme.mutedText)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Rectangle().fill(Theme.hairline).frame(height: 0.75)
            }
            .padding(.vertical, 2)
        } else {
            VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 6) {
                if !message.reasoning.isEmpty {
                    AssistantReasoningRow(
                        reasoning: message.reasoning,
                        zoom: zoom,
                        autoExpand: !highlightQuery.isEmpty
                            && message.reasoning.localizedCaseInsensitiveContains(highlightQuery)
                    )
                }

                if !message.stepItems.isEmpty {
                    AssistantStepGroup(
                        steps: message.stepItems,
                        zoom: zoom,
                        highlightQuery: highlightQuery
                    )
                }

                let hasCards = !message.proposals.isEmpty
                    || !message.namesProposals.isEmpty
                    || !message.interpretations.isEmpty
                    || !message.constraintProposals.isEmpty
                    || !message.openings.isEmpty
                    || !message.saves.isEmpty
                    || !message.figures.isEmpty
                    || !message.fits.isEmpty

                if message.role == .user || !message.text.isEmpty || isStreaming
                    || !hasCards || message.interrupted {
                    if message.role == .user {
                        userBubble
                    } else {
                        assistantBubble
                    }
                }

                if message.role == .assistant, !isStreaming, let audit = message.claimAudit,
                   audit.checked > 0 {
                    AssistantClaimAuditBadge(audit: audit, baseFontSize: baseFontSize)
                }

                if !message.notes.isEmpty {
                    VStack(alignment: .leading, spacing: 3) {
                        ForEach(Array(message.notes.enumerated()), id: \.offset) { _, note in
                            HStack(alignment: .firstTextBaseline, spacing: 5) {
                                Image(systemName: "arrow.triangle.2.circlepath")
                                    .font(.system(size: 9.5))
                                    .foregroundStyle(Theme.mutedText)
                                Text(note)
                                    .font(AssistantTypography.bodyFont(
                                        size: max(9.5, baseFontSize - 1.5)))
                                    .foregroundStyle(Theme.mutedText)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            .padding(.horizontal, 4)
                        }
                    }
                }

                ForEach(message.figures) { fig in
                    AssistantFigureCard(figure: fig, baseFontSize: baseFontSize)
                }

                ForEach(Array(message.proposals.enumerated()), id: \.offset) { idx, p in
                    AssistantProposalCard(proposal: p, messageID: message.id, index: idx,
                                          baseFontSize: baseFontSize)
                }
                ForEach(Array(message.namesProposals.enumerated()), id: \.offset) { idx, np in
                    AssistantNamesCard(proposal: np, messageID: message.id, index: idx,
                                       baseFontSize: baseFontSize)
                }
                ForEach(Array(message.constraintProposals.enumerated()), id: \.offset) { idx, cp in
                    AssistantConstraintsCard(proposal: cp, messageID: message.id, index: idx,
                                             baseFontSize: baseFontSize)
                }
                ForEach(Array(message.interpretations.enumerated()), id: \.offset) { idx, ip in
                    AssistantInterpretationCard(proposal: ip, messageID: message.id, index: idx,
                                                baseFontSize: baseFontSize)
                }
                ForEach(Array(message.openings.enumerated()), id: \.offset) { idx, o in
                    AssistantOpeningCard(opening: o, messageID: message.id, index: idx,
                                         baseFontSize: baseFontSize)
                }
                ForEach(Array(message.saves.enumerated()), id: \.offset) { idx, s in
                    AssistantSaveCard(messageID: message.id, index: idx, save: s,
                                      baseFontSize: baseFontSize)
                }
                ForEach(Array(message.fits.enumerated()), id: \.offset) { _, fit in
                    AssistantFitRow(fit: fit, baseFontSize: baseFontSize)
                }

                if message.role == .assistant && !isStreaming && !message.text.isEmpty {
                    HStack(spacing: 10) {
                        Button {
                            onCopy(message.text)
                            justCopied = true
                            Task {
                                try? await Task.sleep(for: .seconds(1.5))
                                justCopied = false
                            }
                        } label: {
                            Label(justCopied ? L.text("Copied", "已复制")
                                  : L.text("Copy", "复制"),
                                  systemImage: justCopied ? "checkmark" : "doc.on.doc")
                                .font(.system(size: 10.5))
                                .foregroundStyle(justCopied ? Theme.good : Theme.mutedText)
                        }
                        .buttonStyle(.borderless)
                        .opacity(hovered || justCopied ? 1 : 0)

                        if isLastAssistant, !chat.sending, let onRegenerate {
                            Button(action: onRegenerate) {
                                Label(L.text("Regenerate", "重新生成"),
                                      systemImage: "arrow.clockwise")
                                    .font(.system(size: 10.5))
                                    .foregroundStyle(Theme.mutedText)
                            }
                            .buttonStyle(.borderless)
                            .opacity(hovered ? 1 : 0)
                        }
                        Spacer()
                    }
                    .frame(height: 16)
                    .animation(.easeOut(duration: 0.12), value: hovered)
                } else if message.role == .user && !chat.sending, let onEditUser {
                    HStack(spacing: 8) {
                        Spacer()
                        Button(action: onEditUser) {
                            Label(L.text("Edit", "编辑"), systemImage: "pencil")
                                .font(.system(size: 10.5))
                                .foregroundStyle(Theme.mutedText)
                        }
                        .buttonStyle(.borderless)
                        .opacity(hovered ? 1 : 0)
                    }
                    .frame(height: 15)
                    .animation(.easeOut(duration: 0.12), value: hovered)
                }
            }
            .frame(maxWidth: .infinity, alignment: message.role == .user ? .trailing : .leading)
            .onHover { hovered = $0 }
            .accessibilityElement(children: .contain)
            .accessibilityLabel(message.role == .user
                                ? L.text("You", "你的提问")
                                : L.text("AI assistant", "AI 助手"))
        }
    }

    private var userBubble: some View {
        VStack(alignment: .trailing, spacing: 4) {
            if !message.attachments.isEmpty {
                HStack(spacing: 5) {
                    Spacer(minLength: 36)
                    ForEach(message.attachments) { att in
                        HStack(spacing: 4) {
                            if att.kind == .image, let url = att.dataURL,
                               let img = DataURLImage.decode(url) {
                                Image(nsImage: img)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .frame(width: 18, height: 18)
                                    .clipShape(RoundedRectangle(cornerRadius: 3))
                            } else {
                                Image(systemName: att.kind == .image ? "photo" : "paperclip")
                                    .font(.system(size: 10))
                                    .foregroundStyle(Theme.accent)
                            }
                            Text(att.name)
                                .font(.system(size: 10.5))
                                .foregroundStyle(Theme.mutedText)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .frame(maxWidth: 150)
                        }
                        .padding(.horizontal, 7).padding(.vertical, 3)
                        .background(Theme.inset,
                                    in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                }
            }
            HStack {
                Spacer(minLength: 36)
                Text(MarkdownText.inline(message.text, bodySize: baseFontSize,
                                         codeSize: max(8.5, baseFontSize - 1.5)))
                    .lineSpacing(3)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(Theme.accentWash,
                                in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .stroke(isActiveHit ? Theme.accent : Color.clear, lineWidth: 1.5)
                    )
                    .contextMenu { bubbleMenu }
            }
        }
    }

    private var assistantBubble: some View {
        Group {
            if !message.text.isEmpty {
                StreamingMarkdownText(
                    text: message.text,
                    isStreaming: isStreaming,
                    zoom: zoom,
                    highlightQuery: highlightQuery
                )
                .foregroundStyle(message.failed ? Theme.critical : Theme.text)
            } else if isStreaming {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.mini)
                    Text(chat.currentActivity.isEmpty
                         ? L.text("Thinking…", "思考中…")
                         : chat.currentActivity)
                        .font(.system(size: max(10, baseFontSize - 1)))
                        .foregroundStyle(Theme.mutedText)
                }
                .padding(.vertical, 2)
            } else if message.interrupted {
                Text(L.text("(stopped)", "（已停止）"))
                    .font(.system(size: baseFontSize - 1))
                    .foregroundStyle(Theme.mutedText)
            } else {
                Text(L.text("(no reply)", "（无回复）"))
                    .font(.system(size: baseFontSize - 1))
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, message.failed ? 10 : 2)
        .padding(.vertical, message.failed ? 8 : 1)
        .background(
            message.failed ? Theme.critical.opacity(0.09) : Color.clear,
            in: RoundedRectangle(cornerRadius: 8, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .stroke(isActiveHit ? Theme.accent
                        : (message.failed ? Theme.critical.opacity(0.32) : Color.clear),
                        lineWidth: isActiveHit ? 1.5 : 1)
        )
        .contextMenu { bubbleMenu }
    }

    @ViewBuilder
    private var bubbleMenu: some View {
        if message.role == .user, !chat.sending, let onEditUser {
            Button(L.text("Edit & resend", "编辑并重发")) { onEditUser() }
            Divider()
        }
        if isLastAssistant, message.role == .assistant, !chat.sending, let onRegenerate {
            Button(L.text("Regenerate reply", "重新生成回答")) { onRegenerate() }
            Divider()
        }
        if !message.text.isEmpty {
            Button(L.text("Copy text", "复制正文")) { onCopy(message.text) }
        }
        Button(L.text("Copy message", "复制此条消息")) { onCopy(message.transcriptEntry) }
        Button(L.text("Copy conversation", "复制整段对话")) { onCopy(chat.transcriptPlainText()) }
        Divider()
        Button(L.text("Find in conversation…", "在对话中查找…")) { onFind() }
    }
}

// MARK: - Reasoning

struct AssistantReasoningRow: View {
    @Environment(AppModel.self) private var app
    let reasoning: String
    let zoom: Double
    var autoExpand = false
    @State private var expanded = false

    private var isExpanded: Bool { expanded || autoExpand }
    private var L: Language { app.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button { expanded.toggle() } label: {
                HStack(spacing: 6) {
                    Image(systemName: "brain")
                        .font(.system(size: 10))
                        .foregroundStyle(Theme.accent)
                    Text(L.text("Reasoning", "思考过程"))
                        .font(.system(size: max(9.5, 11 + CGFloat(zoom)), weight: .medium))
                        .foregroundStyle(Theme.mutedText)
                    Text("(\(reasoning.count) \(L.text("chars", "字")))")
                        .font(.system(size: 10).monospacedDigit())
                        .foregroundStyle(Theme.mutedText.opacity(0.75))
                    Spacer(minLength: 0)
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(Theme.mutedText)
                }
                .padding(.horizontal, 8).padding(.vertical, 4)
                .background(Theme.inset.opacity(0.65),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                ScrollView(.vertical, showsIndicators: true) {
                    Text(reasoning)
                        .font(AssistantTypography.bodyFont(size: max(9.5, 11 + CGFloat(zoom))))
                        .foregroundStyle(Theme.mutedText)
                        .lineSpacing(2.5)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                }
                .frame(maxHeight: 200)
                .background(Theme.inset.opacity(0.45),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(Theme.hairline, lineWidth: 0.75)
                )
            }
        }
    }
}

// MARK: - Step group

struct AssistantStepGroup: View {
    @Environment(AppModel.self) private var app
    let steps: [AssistantStep]
    let zoom: Double
    let highlightQuery: String
    @State private var expanded = false

    private var L: Language { app.language }

    private var hasFindHit: Bool {
        guard !highlightQuery.isEmpty else { return false }
        return steps.contains {
            $0.callLine.localizedCaseInsensitiveContains(highlightQuery)
                || $0.output.localizedCaseInsensitiveContains(highlightQuery)
        }
    }

    private var shouldFoldByDefault: Bool {
        steps.count >= 4
            && steps.allSatisfy({ $0.completed && !$0.isError })
            && !hasFindHit
    }

    private var totalSeconds: TimeInterval {
        steps.compactMap(\.elapsedSeconds).reduce(0, +)
    }

    private var formattedTotal: String? {
        guard totalSeconds >= 0.05 else { return nil }
        return totalSeconds < 10
            ? String(format: "%.1fs", totalSeconds)
            : String(format: "%.0fs", totalSeconds)
    }

    var body: some View {
        if shouldFoldByDefault && !expanded {
            Button { expanded = true } label: {
                HStack(spacing: 6) {
                    Circle().fill(Theme.good).frame(width: 6.5, height: 6.5)
                    Text(L.text("Used \(steps.count) tools", "调用了 \(steps.count) 个工具"))
                        .font(.system(size: max(9.5, 11 + CGFloat(zoom)), weight: .medium))
                        .foregroundStyle(Theme.mutedText)
                    if let dur = formattedTotal {
                        Text("· \(dur)")
                            .font(.system(size: 10).monospacedDigit())
                            .foregroundStyle(Theme.mutedText.opacity(0.8))
                    }
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(Theme.mutedText)
                }
                .padding(.horizontal, 8).padding(.vertical, 4)
                .background(Theme.inset.opacity(0.75),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        } else {
            VStack(alignment: .leading, spacing: 2.5) {
                if shouldFoldByDefault {
                    Button { expanded = false } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "chevron.down")
                                .font(.system(size: 8.5, weight: .semibold))
                            Text(L.text("Hide \(steps.count) tool calls",
                                        "收起 \(steps.count) 次工具调用"))
                                .font(.system(size: 10.5))
                        }
                        .foregroundStyle(Theme.mutedText)
                        .padding(.horizontal, 4)
                    }
                    .buttonStyle(.plain)
                }
                ForEach(steps) { step in
                    AssistantStepRow(
                        step: step,
                        zoom: zoom,
                        forceExpand: !highlightQuery.isEmpty
                            && step.output.localizedCaseInsensitiveContains(highlightQuery)
                    )
                }
            }
        }
    }
}

struct AssistantStepRow: View {
    @Environment(AppModel.self) private var app
    let step: AssistantStep
    let zoom: Double
    var forceExpand = false
    @State private var expanded = false
    @State private var errorCollapsed = false

    private var L: Language { app.language }

    private var canExpand: Bool {
        !step.output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var showOutput: Bool {
        guard canExpand else { return false }
        if forceExpand { return true }
        if step.isError { return !errorCollapsed }
        return expanded
    }

    private var statusText: String {
        if step.isError { return L.text("failed", "失败") }
        if step.completed { return L.text("completed", "已完成") }
        return L.text("running", "运行中")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button {
                guard canExpand else { return }
                if step.isError { errorCollapsed.toggle() } else { expanded.toggle() }
            } label: {
                HStack(spacing: 6) {
                    if !step.completed && !step.isError {
                        ProgressView().controlSize(.mini)
                            .scaleEffect(0.75)
                            .frame(width: 10, height: 10)
                    } else {
                        Circle()
                            .fill(step.isError ? Theme.critical : Theme.good)
                            .frame(width: 6.5, height: 6.5)
                    }
                    HStack(spacing: 0) {
                        Text(step.name)
                            .foregroundStyle(Theme.text)
                        if !step.args.isEmpty {
                            Text("(\(step.args))")
                                .foregroundStyle(Theme.mutedText)
                        }
                    }
                    .font(AssistantTypography.monoFont(size: max(8.5, 11 + CGFloat(zoom))))
                    .lineLimit(1)
                    .truncationMode(.tail)
                    Spacer(minLength: 0)
                    if step.completed, let sec = step.elapsedSeconds, sec >= 0.05 {
                        Text(sec < 10 ? String(format: "%.1fs", sec) : String(format: "%.0fs", sec))
                            .font(.system(size: 9.5).monospacedDigit())
                            .foregroundStyle(Theme.mutedText.opacity(0.75))
                    }
                    if canExpand {
                        Image(systemName: showOutput ? "chevron.down" : "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(Theme.mutedText)
                    }
                }
                .padding(.horizontal, 8).padding(.vertical, 4)
                .background(Theme.inset.opacity(0.8),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(step.callLine)
            .accessibilityLabel("\(step.name), \(statusText)")

            if !step.completed && !step.progress.isEmpty {
                HStack(spacing: 5) {
                    Text("↳")
                        .font(.system(size: 10))
                        .foregroundStyle(Theme.accent)
                    Text(step.progress)
                        .font(.system(size: max(9, 10.5 + CGFloat(zoom))).monospacedDigit())
                        .foregroundStyle(Theme.mutedText)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .padding(.leading, 18)
            }

            if showOutput {
                if step.isError {
                    ScrollView(.vertical, showsIndicators: true) {
                        Text(step.output)
                            .font(AssistantTypography.bodyFont(size: max(9, 11 + CGFloat(zoom))))
                            .foregroundStyle(Theme.critical)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                    }
                    .frame(maxHeight: 160)
                    .background(Theme.critical.opacity(0.07),
                                in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .strokeBorder(Theme.critical.opacity(0.32), lineWidth: 0.75)
                    )
                } else {
                    ScrollView([.vertical, .horizontal], showsIndicators: true) {
                        Text(step.output)
                            .font(AssistantTypography.monoFont(size: max(8.5, 10.5 + CGFloat(zoom))))
                            .foregroundStyle(Theme.mutedText)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                    }
                    .frame(maxHeight: 180)
                    .background(Theme.inset.opacity(0.55),
                                in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .strokeBorder(Theme.hairline, lineWidth: 0.75)
                    )
                }
            }
        }
    }
}

// MARK: - Anti-hallucination numeric claim verification badge (1:1 parity with cume)

struct AssistantClaimAuditBadge: View {
    @Environment(AppModel.self) private var app
    let audit: AssistantClaimAudit
    let baseFontSize: CGFloat
    @State private var showDetails = false

    private var L: Language { app.language }
    private var isWarning: Bool { audit.status == "warning" || !audit.flagged.isEmpty }
    private var badgeColor: Color { isWarning ? Theme.warning : Theme.good }

    var body: some View {
        Button {
            if isWarning { showDetails.toggle() }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: isWarning ? "exclamationmark.triangle.fill" : "checkmark.seal.fill")
                    .font(.system(size: 9.5))
                if isWarning {
                    Text(L.text(
                        "\(audit.flagged.count) unverified metric(s) (\(audit.matched)/\(audit.checked) grounded)",
                        "\(audit.flagged.count) 项指标待核对（已核验 \(audit.matched)/\(audit.checked)）"
                    ))
                } else {
                    Text(L.text(
                        "Grounded (\(audit.matched)/\(audit.checked) metrics verified)",
                        "数值已核验（\(audit.matched)/\(audit.checked) 项指标匹配引擎输出）"
                    ))
                }
            }
            .font(.system(size: max(9.5, baseFontSize - 2.5), weight: .medium))
            .foregroundStyle(badgeColor)
            .padding(.horizontal, 7).padding(.vertical, 2.5)
            .background(badgeColor.opacity(0.11), in: Capsule())
            .overlay(Capsule().strokeBorder(badgeColor.opacity(0.32), lineWidth: 0.75))
        }
        .buttonStyle(.plain)
        .popover(isPresented: $showDetails, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 6) {
                Label(
                    L.text("Quantitative Claim Audit", "数值核验详情"),
                    systemImage: "exclamationmark.triangle.fill"
                )
                .font(.caption.weight(.semibold))
                .foregroundStyle(Theme.warning)
                if !audit.summary.isEmpty {
                    Text(audit.summary)
                        .font(.caption)
                        .foregroundStyle(Theme.mutedText)
                }
                ForEach(audit.flagged) { flag in
                    HStack(alignment: .top, spacing: 6) {
                        Text("\(flag.metric)=\(flag.claimed)")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundStyle(Theme.text)
                        Text(flag.reason)
                            .font(.caption)
                            .foregroundStyle(Theme.mutedText)
                    }
                }
            }
            .padding(12)
            .frame(maxWidth: 340, alignment: .leading)
        }
        .help(audit.summary.isEmpty
              ? L.text("Verified against this turn's engine tool outputs", "已与本轮引擎工具输出交叉核验")
              : audit.summary)
    }
}

// MARK: - Card action button

private struct CardActionButton: View {
    let title: String
    var prominent: Bool = true
    var disabled: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 11.5, weight: prominent ? .semibold : .medium))
                .foregroundStyle(prominent ? Theme.onAction : Theme.text)
                .padding(.horizontal, 10).padding(.vertical, 5)
                .background(
                    prominent
                        ? (disabled ? Theme.accentFill.opacity(0.45) : Theme.accentFill)
                        : Theme.inset,
                    in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(prominent ? Color.clear : Theme.hairline, lineWidth: 0.75)
                )
        }
        .buttonStyle(.plain)
        .disabled(disabled)
    }
}

// MARK: - Set-up proposal

struct AssistantProposalCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantProposal
    let messageID: UUID
    let index: Int
    let baseFontSize: CGFloat

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }

    private func localizedConfidence(_ raw: String) -> String {
        switch raw.lowercased() {
        case "high": return L.text("high", "高")
        case "moderate", "medium": return L.text("moderate", "中")
        case "low": return L.text("low", "低")
        default: return raw
        }
    }

    var body: some View {
        let p = proposal
        let busy = app.busy
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "checkmark.seal.fill")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Recommended set-up", "推荐的建模设置"))
                    .font(.callout).fontWeight(.semibold)
                Spacer(minLength: 4)
                if !p.confidence.isEmpty {
                    let conf = localizedConfidence(p.confidence)
                    Text(L.text("conf. \(conf)", "置信度 \(conf)"))
                        .font(.caption2).foregroundStyle(Theme.mutedText)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(Theme.inset, in: Capsule())
                }
            }
            HStack(spacing: 5) {
                Text(L.text("target", "目标"))
                    .font(.caption2).foregroundStyle(Theme.mutedText)
                Text(p.target.isEmpty ? "—" : p.target)
                    .font(AssistantTypography.monoFont(size: max(10, baseFontSize - 1.5)))
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(Theme.inset, in: RoundedRectangle(cornerRadius: 5))
                Text(L.text("predictors", "预测变量"))
                    .font(.caption2).foregroundStyle(Theme.mutedText)
                Text("\(p.predictors.count)")
                    .font(.caption.monospacedDigit())
            }
            if !p.predictors.isEmpty {
                Text(p.predictors.joined(separator: ", "))
                    .font(.caption).foregroundStyle(Theme.mutedText)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let bend = p.bend, let summary = p.bendSummary, !summary.isEmpty {
                Label(L.text("Scan context: bend \(bend)", "扫描上下文：拐点 \(bend)"),
                      systemImage: "chart.xyaxis.line")
                    .font(.caption2).foregroundStyle(Theme.mutedText)
            }
            if !p.reasons.isEmpty {
                Text(MarkdownText.inline(p.reasons, bodySize: max(10.5, baseFontSize - 1.5),
                                         codeSize: max(9, baseFontSize - 2.5)))
                    .lineSpacing(2.5)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if !p.changeIf.isEmpty {
                Text(MarkdownText.inline(
                    L.text("What would change this call: ", "可能改变此判断的因素：") + p.changeIf,
                    bodySize: max(9.5, baseFontSize - 2),
                    codeSize: max(8.5, baseFontSize - 3)))
                    .foregroundStyle(Theme.mutedText)
                    .lineSpacing(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if p.carriedOut {
                Label(L.text("Carried out at once (full automatic is on)",
                             "已立即执行（全自动开启）"),
                      systemImage: "bolt.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else if p.applied {
                Label(L.text("Applied", "已应用"), systemImage: "checkmark.circle.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else {
                CardActionButton(
                    title: L.text("Apply set-up and train", "应用设置并训练"),
                    prominent: true,
                    disabled: busy
                ) {
                    chat.applyProposal(messageID: messageID, index: index, app)
                }
                .padding(.top, 2)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }
}

// MARK: - Factor names

struct AssistantNamesCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantNamesProposal
    let messageID: UUID
    let index: Int
    let baseFontSize: CGFloat

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }

    private func localizedBasis(_ basis: String) -> String {
        switch basis {
        case "by markers": return L.text("markers", "示踪物")
        case "by library": return L.text("library", "谱库")
        case "contested": return L.text("contested", "与示踪物分歧")
        case "by assistant": return L.text("assistant*", "助手推断*")
        default: return basis
        }
    }

    var body: some View {
        let np = proposal
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "tag.fill")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Proposed factor names", "建议的因子名称"))
                    .font(.callout).fontWeight(.semibold)
            }
            VStack(alignment: .leading, spacing: 3) {
                ForEach(Array(np.names.enumerated()), id: \.offset) { idx, name in
                    let adj = np.adjudication.first(where: { $0.index == idx + 1 })
                    HStack(spacing: 6) {
                        Text("F\(idx + 1)")
                            .font(.caption.monospacedDigit().weight(.semibold))
                            .foregroundStyle(Theme.mutedText)
                            .frame(width: 24, alignment: .leading)
                        Text(adj?.starred == true ? "\(name) *" : name)
                            .font(AssistantTypography.bodyFont(size: max(10.5, baseFontSize - 1)))
                        Spacer(minLength: 4)
                        if let adj, !adj.basis.isEmpty {
                            Text(localizedBasis(adj.basis))
                                .font(.caption2)
                                .foregroundStyle(adj.basis == "contested" ? Theme.warning
                                                 : (adj.starred ? Theme.mutedText : Theme.good))
                                .padding(.horizontal, 5).padding(.vertical, 1.5)
                                .background(Theme.inset, in: Capsule())
                        }
                    }
                }
            }
            if !np.reasons.isEmpty {
                Text(MarkdownText.inline(np.reasons, bodySize: max(10, baseFontSize - 1.5),
                                         codeSize: max(9, baseFontSize - 2.5)))
                    .foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let err = np.applyError {
                Text(err).font(.caption2).foregroundStyle(Theme.critical)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if np.carriedOut {
                Label(L.text("Applied automatically (full automatic is on)",
                             "已自动应用（全自动开启）"),
                      systemImage: "bolt.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else if np.applied {
                Label(L.text("Names applied", "已应用因子名称"),
                      systemImage: "checkmark.circle.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else {
                CardActionButton(
                    title: L.text("Apply factor names", "应用因子名称"),
                    prominent: true
                ) {
                    chat.applyNames(messageID: messageID, index: index, app)
                }
                .padding(.top, 2)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }
}

// MARK: - Constraints

struct AssistantConstraintsCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantConstraintsProposal
    let messageID: UUID
    let index: Int
    let baseFontSize: CGFloat

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }

    var body: some View {
        let cp = proposal
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "lock.shield")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Proposed profile constraints", "建议的源谱约束"))
                    .font(.callout).fontWeight(.semibold)
                Spacer(minLength: 4)
                Text("a = \(String(format: "%g", cp.aValue))")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(Theme.inset, in: Capsule())
            }
            if !cp.spec.isEmpty {
                Text(cp.spec)
                    .font(AssistantTypography.monoFont(size: max(9.5, baseFontSize - 2)))
                    .textSelection(.enabled)
                    .padding(6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Theme.inset,
                                in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            if !cp.reasons.isEmpty {
                Text(MarkdownText.inline(cp.reasons, bodySize: max(10, baseFontSize - 1.5),
                                         codeSize: max(9, baseFontSize - 2.5)))
                    .foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if cp.applied {
                Label(L.text("Staged in the model form (not started automatically)",
                             "已填入建模设置（未自动运行）"),
                      systemImage: "checkmark.circle.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else {
                CardActionButton(
                    title: L.text("Stage in the model form", "填入建模设置"),
                    prominent: true
                ) {
                    chat.applyConstraints(messageID: messageID, index: index, app)
                }
                .padding(.top, 2)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }
}

// MARK: - Interpretation

struct AssistantInterpretationCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantInterpretationProposal
    let messageID: UUID
    let index: Int
    let baseFontSize: CGFloat
    @State private var expanded = false

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }

    var body: some View {
        let ip = proposal
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "doc.richtext")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Report interpretation", "报告结果解读"))
                    .font(.callout).fontWeight(.semibold)
                Spacer(minLength: 4)
                Button(expanded ? L.text("Hide preview", "收起预览")
                       : L.text("Preview", "预览全文")) {
                    expanded.toggle()
                }
                .controlSize(.mini)
            }
            if expanded {
                ScrollView(.vertical, showsIndicators: true) {
                    Text(ip.text)
                        .font(AssistantTypography.bodyFont(size: max(10, baseFontSize - 1.5)))
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                }
                .frame(maxHeight: 180)
                .background(Theme.inset.opacity(0.6),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            } else {
                Text(ip.text)
                    .font(AssistantTypography.bodyFont(size: max(10, baseFontSize - 1.5)))
                    .foregroundStyle(Theme.mutedText)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text(L.text("Marked AI-generated in the report; verify before citing.",
                        "报告中会标注为 AI 生成，引用前请核验。"))
                .font(.caption2).foregroundStyle(Theme.mutedText)
            if let err = ip.applyError {
                Text(err).font(.caption2).foregroundStyle(Theme.critical)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if ip.carriedOut {
                Label(L.text("Written into report (full automatic is on)",
                             "已写入报告（全自动开启）"),
                      systemImage: "bolt.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else if ip.applied {
                HStack(spacing: 8) {
                    Label(L.text("Written into report", "已写入报告"),
                          systemImage: "checkmark.circle.fill")
                        .font(.caption2).foregroundStyle(Theme.good)
                    Spacer()
                    Button(L.text("Open Report", "打开报告")) { app.panel = .report }
                        .controlSize(.mini)
                }
            } else {
                CardActionButton(
                    title: L.text("Write into the report", "写入报告"),
                    prominent: true
                ) {
                    chat.applyInterpretation(messageID: messageID, index: index, app)
                }
                .padding(.top, 2)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }
}

// MARK: - Opening

struct AssistantOpeningCard: View {
    @Environment(AppModel.self) private var app
    let opening: AssistantOpening
    let messageID: UUID
    let index: Int
    let baseFontSize: CGFloat

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }

    var body: some View {
        let o = opening
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "doc.text.magnifyingglass")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Open a result file", "打开结果文件"))
                    .font(.callout).fontWeight(.semibold)
            }
            Text((o.path as NSString).lastPathComponent)
                .font(.caption).lineLimit(2).truncationMode(.middle)
                .help(o.path)
            if !o.reasons.isEmpty {
                Text(MarkdownText.inline(o.reasons, bodySize: max(10.5, baseFontSize - 1.5),
                                         codeSize: max(9, baseFontSize - 2.5)))
                    .lineSpacing(2.5)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let err = o.openError {
                Text(err).font(.caption2).foregroundStyle(Theme.critical)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if o.carriedOut {
                Label(L.text("Opened at once (full automatic is on)",
                             "已立即打开（全自动开启）"),
                      systemImage: "bolt.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else if o.applied {
                Label(L.text("Opened", "已打开"), systemImage: "checkmark.circle.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else {
                CardActionButton(title: L.text("Open results", "打开结果"), prominent: true) {
                    chat.applyOpening(messageID: messageID, index: index, path: o.path, app)
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }
}

// MARK: - Save

struct AssistantSaveCard: View {
    @Environment(AppModel.self) private var app
    let messageID: UUID
    let index: Int
    let save: AssistantSave
    let baseFontSize: CGFloat
    @State private var failure: String?
    @State private var saving = false

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }

    var body: some View {
        let revealTarget = save.savedFolder.isEmpty ? save.autoFolder : save.savedFolder
        let errText = failure ?? save.saveError
        let inFlight = saving || save.isSaving
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "square.and.arrow.down")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Save what is on screen", "保存当前结果"))
                    .font(.callout).fontWeight(.semibold)
                Spacer()
                if inFlight {
                    ProgressView().controlSize(.mini)
                }
            }
            Text(L.text("To save: ", "待保存：") + itemsLine)
                .font(.caption).fixedSize(horizontal: false, vertical: true)
            if !save.reasons.isEmpty {
                Text(MarkdownText.inline(save.reasons, bodySize: max(10, baseFontSize - 2),
                                         codeSize: max(8.5, baseFontSize - 3)))
                    .foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let errText {
                Text(errText).font(.caption2).foregroundStyle(Theme.critical)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 6) {
                    if save.carriedOut && !save.autoFolder.isEmpty {
                        CardActionButton(title: L.text("Retry", "重试"), prominent: false) {
                            chat.retryAutoSave(messageID: messageID, index: index, app)
                        }
                    }
                    CardActionButton(
                        title: L.text("Choose folder…", "另选文件夹…"),
                        prominent: false
                    ) { chooseFolder() }
                }
            } else if inFlight {
                Label(L.text("Saving files…", "正在保存文件…"),
                      systemImage: "arrow.down.circle")
                    .font(.caption2).foregroundStyle(Theme.mutedText)
            } else if save.applied {
                if let note = save.savedNote {
                    Text(note).font(.caption2).foregroundStyle(Theme.good)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack(spacing: 8) {
                    Label(save.carriedOut
                          ? L.text("Saved automatically", "已自动保存")
                          : L.text("Saved", "已保存"),
                          systemImage: save.carriedOut ? "bolt.fill" : "checkmark.circle.fill")
                        .font(.caption2).foregroundStyle(Theme.good)
                    Spacer(minLength: 4)
                    if !revealTarget.isEmpty {
                        Button(L.text("Reveal in Finder", "在访达中显示")) {
                            revealInFinder(revealTarget)
                        }
                        .controlSize(.mini)
                    }
                }
            } else {
                CardActionButton(
                    title: L.text("Choose a folder and save…", "选择文件夹并保存…"),
                    prominent: true,
                    disabled: inFlight
                ) { chooseFolder() }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }

    private var itemsLine: String {
        let joiner = app.language == .chinese ? "、" : ", "
        return save.items.map { item in
            switch item {
            case "report": return L.text("the report", "报告")
            case "data": return L.text("the tables", "数据表")
            case "figures": return L.text("the figures", "图")
            case "results": return L.text("the results file", "结果文件")
            case "script": return L.text("the script", "脚本")
            case "session": return L.text("the session", "会话文件")
            default: return item
            }
        }.joined(separator: joiner)
    }

    private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = L.text("Save here", "保存到此")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        saving = true
        failure = nil
        Task {
            do {
                let written = try await chat.saveItems(save, folder: url.path, app: app)
                let names = written.map { ($0 as NSString).lastPathComponent }
                let note = names.isEmpty
                    ? L.text("Saved.", "已保存。")
                    : L.text("Wrote " + names.joined(separator: ", ") + ".",
                             "已写出 " + names.joined(separator: "、") + "。")
                chat.recordSaveReceipt(
                    messageID: messageID, index: index, folder: url.path,
                    writtenCount: written.count, note: note, app: app)
            } catch {
                failure = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
            }
            saving = false
        }
    }
}

// MARK: - Result receipt

struct AssistantFitRow: View {
    @Environment(AppModel.self) private var app
    let fit: AssistantFit
    let baseFontSize: CGFloat

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }

    var body: some View {
        let active = chat.isActive(fit, app)
        let what = active ? L.text("Active results: ", "当前结果：")
            : L.text("Results (not active): ", "结果（非当前）：")
        return VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .top, spacing: 6) {
                Label(what + (fit.path as NSString).lastPathComponent,
                      systemImage: active ? "checkmark.circle.fill" : "shippingbox")
                    .font(AssistantTypography.bodyFont(size: max(10, baseFontSize - 1.5)))
                    .foregroundStyle(active ? Theme.good : Theme.mutedText)
                    .lineLimit(2).truncationMode(.middle)
                    .help(fit.path)
                Spacer(minLength: 4)
                Button { revealInFinder(fit.path) } label: {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 10.5))
                        .foregroundStyle(Theme.mutedText)
                }
                .buttonStyle(.borderless)
                .helpAndLabel(L.text("Reveal in Finder", "在访达中显示"))
            }
            HStack(spacing: 6) {
                if !active {
                    Button(L.text("Make active", "设为当前结果")) {
                        chat.makeFitActive(fit, app)
                    }
                    .controlSize(.mini)
                } else if fit.isRunArchive {
                    Button(L.text("Open run steps", "打开运行步骤")) { app.panel = .pdp }
                        .controlSize(.mini)
                } else {
                    Button(L.text("Open series", "打开序列")) { app.panel = .normalise }
                        .controlSize(.mini)
                }
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }
}

// MARK: - Figure

struct AssistantFigureCard: View {
    @Environment(AppModel.self) private var app
    let figure: AssistantFigure
    let baseFontSize: CGFloat
    @State private var showPreview = false

    private var L: Language { app.language }

    private var diskImage: NSImage? {
        guard figure.dataURL.isEmpty, let path = figure.path, !path.isEmpty else { return nil }
        return NSImage(contentsOfFile: path)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "photo")
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.accent)
                Text(figure.title)
                    .font(.system(size: max(10.5, baseFontSize - 1.5), weight: .semibold))
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 4)
                if let path = figure.path, !path.isEmpty {
                    Button { revealInFinder(path) } label: {
                        Image(systemName: "folder")
                            .font(.system(size: 10.5))
                            .foregroundStyle(Theme.mutedText)
                    }
                    .buttonStyle(.borderless)
                    .helpAndLabel(L.text("Reveal in Finder", "在访达中显示"))
                }
                Button { showPreview = true } label: {
                    Image(systemName: "arrow.up.left.and.arrow.down.right")
                        .font(.system(size: 10.5))
                        .foregroundStyle(Theme.mutedText)
                }
                .buttonStyle(.borderless)
                .helpAndLabel(L.text("Inspect figure", "查看大图"))
            }

            Button { showPreview = true } label: {
                figureContent
                    .frame(maxWidth: .infinity)
                    .frame(maxHeight: 220)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .strokeBorder(Theme.hairline, lineWidth: 0.5)
                    )
            }
            .buttonStyle(.plain)
            .help(L.text("Click to inspect full figure", "点击查看大图"))
        }
        .padding(9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
        .sheet(isPresented: $showPreview) {
            VStack(spacing: 12) {
                HStack {
                    Text(figure.title).font(.headline)
                    Spacer()
                    if let path = figure.path, !path.isEmpty {
                        Button(L.text("Reveal in Finder", "在访达中显示")) {
                            revealInFinder(path)
                        }
                        .controlSize(.small)
                    }
                    Button(L.text("Close", "关闭")) { showPreview = false }
                        .controlSize(.small)
                }
                figureContent
                    .frame(minWidth: 520, maxWidth: 920, minHeight: 360, maxHeight: 680)
                    .background(Color.white, in: RoundedRectangle(cornerRadius: 8))
            }
            .padding(16)
        }
    }

    @ViewBuilder
    private var figureContent: some View {
        if !figure.dataURL.isEmpty {
            DataURLImage(dataURL: figure.dataURL)
        } else if let img = diskImage {
            Image(nsImage: img)
                .resizable()
                .aspectRatio(contentMode: .fit)
        } else {
            Text(L.text("Figure preview unavailable", "图像预览不可用"))
                .font(.caption)
                .foregroundStyle(Theme.mutedText)
                .padding(16)
        }
    }
}

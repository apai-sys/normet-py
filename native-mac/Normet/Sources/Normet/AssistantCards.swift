import AppKit
import SwiftUI

// MARK: - Shared chrome

private struct AssistantCardSurface: ViewModifier {
    let radius: CGFloat
    @Environment(\.colorScheme) private var scheme
    private var shape: RoundedRectangle { RoundedRectangle(cornerRadius: radius, style: .continuous) }

    func body(content: Content) -> some View {
        content
            .background(Theme.card, in: shape)
            .overlay(shape.strokeBorder(Theme.hairline, lineWidth: scheme == .dark ? 0.9 : 0.75))
            .shadow(color: .black.opacity(scheme == .dark ? 0 : 0.04), radius: 2.5, y: 1)
    }
}

extension View {
    func assistantCard(radius: CGFloat = 10) -> some View { modifier(AssistantCardSurface(radius: radius)) }
    func helpAndLabel(_ text: String) -> some View { help(text).accessibilityLabel(text) }
}

private struct CardShell<HeaderExtra: View, Content: View>: View {
    let symbol: String, title: String; var padding: CGFloat = 10
    @ViewBuilder let headerExtra: () -> HeaderExtra; @ViewBuilder let content: () -> Content
    init(symbol: String, title: String, padding: CGFloat = 10, @ViewBuilder headerExtra: @escaping () -> HeaderExtra = { EmptyView() }, @ViewBuilder content: @escaping () -> Content) {
        self.symbol = symbol; self.title = title; self.padding = padding; self.headerExtra = headerExtra; self.content = content
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) { Image(systemName: symbol).foregroundStyle(Theme.accent); Text(title).font(.callout).fontWeight(.semibold); Spacer(minLength: 4); headerExtra() }
            content()
        }.padding(padding).frame(maxWidth: .infinity, alignment: .leading).assistantCard()
    }
}

@MainActor private func statusLabel(_ text: String, symbol: String, color: Color = Theme.good) -> some View {
    Label(text, systemImage: symbol).font(.caption2).foregroundStyle(color)
}

@MainActor private func inlineMarkdown(_ text: String, body: CGFloat, code: CGFloat, muted: Bool = false) -> some View {
    Text(MarkdownText.inline(text, bodySize: body, codeSize: code)).foregroundStyle(muted ? Theme.mutedText : Theme.text).fixedSize(horizontal: false, vertical: true)
}

@MainActor private struct ProposalFooter: View {
    let carriedOut, applied: Bool; var error: String? = nil; let carriedText, appliedText, actionTitle: String
    var disabled = false; var padTop = true; var trailingApplied: AnyView? = nil; let action: () -> Void
    var body: some View {
        if let error { Text(error).font(.caption2).foregroundStyle(Theme.critical).fixedSize(horizontal: false, vertical: true) }
        if carriedOut { statusLabel(carriedText, symbol: "bolt.fill") }
        else if applied {
            if let trailingApplied { HStack(spacing: 8) { statusLabel(appliedText, symbol: "checkmark.circle.fill"); Spacer(); trailingApplied } }
            else { statusLabel(appliedText, symbol: "checkmark.circle.fill") }
        } else { CardActionButton(title: actionTitle, disabled: disabled, action: action).padding(.top, padTop ? 2 : 0) }
    }
}

struct AssistantErrorBanner: View {
    let message: String
    var body: some View {
        Label(message, systemImage: "exclamationmark.triangle.fill").font(.callout).foregroundStyle(Theme.critical)
            .padding(9).frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.critical.opacity(0.08), in: RoundedRectangle(cornerRadius: 7, style: .continuous))
    }
}

struct DataURLImage: View {
    @Environment(AppModel.self) private var app
    let dataURL: String
    static func decode(_ url: String) -> NSImage? {
        guard let comma = url.firstIndex(of: ","), url[..<comma].contains(";base64"),
              let data = Data(base64Encoded: String(url[url.index(after: comma)...]), options: .ignoreUnknownCharacters) else { return nil }
        return NSImage(data: data)
    }
    var body: some View {
        if let image = Self.decode(dataURL) { Image(nsImage: image).resizable().aspectRatio(contentMode: .fit).accessibilityLabel(app.language.text("Figure", "图像")) }
        else { Text(app.language.text("Figure", "图像")).font(.caption).foregroundStyle(Theme.mutedText).padding(12) }
    }
}

// MARK: - Message row

struct AssistantMessageRow: View {
    @Environment(AppModel.self) private var app
    let message: ChatMessage; let isStreaming: Bool; var isLastAssistant = false; let isActiveHit: Bool
    let highlightQuery: String; let zoom: Double; let onFind: () -> Void; let onCopy: (String) -> Void
    var onRegenerate: (() -> Void)? = nil; var onEditUser: (() -> Void)? = nil
    @State private var hovered = false; @State private var justCopied = false

    private var chat: ChatModel { app.assistantChat }; private var L: Language { app.language }
    private var baseFontSize: CGFloat { max(9, 13 + CGFloat(zoom)) }

    var body: some View {
        if message.role == .divider {
            HStack(spacing: 8) {
                Rectangle().fill(Theme.hairline).frame(height: 0.75)
                Text(message.text).font(.system(size: 10.5)).foregroundStyle(Theme.mutedText).lineLimit(1).truncationMode(.middle)
                Rectangle().fill(Theme.hairline).frame(height: 0.75)
            }.padding(.vertical, 2)
        } else {
            VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 6) {
                if !message.reasoning.isEmpty {
                    AssistantReasoningRow(reasoning: message.reasoning, zoom: zoom,
                        autoExpand: !highlightQuery.isEmpty && message.reasoning.localizedCaseInsensitiveContains(highlightQuery))
                }
                if !message.stepItems.isEmpty { AssistantStepGroup(steps: message.stepItems, zoom: zoom, highlightQuery: highlightQuery) }
                let hasCards = !message.proposals.isEmpty || !message.namesProposals.isEmpty || !message.interpretations.isEmpty
                    || !message.constraintProposals.isEmpty || !message.openings.isEmpty || !message.saves.isEmpty || !message.figures.isEmpty || !message.fits.isEmpty
                if message.role == .user || !message.text.isEmpty || isStreaming || !hasCards || message.interrupted {
                    if message.role == .user { userBubble } else { assistantBubble }
                }
                if message.role == .assistant, !isStreaming, let audit = message.claimAudit, audit.checked > 0 {
                    AssistantClaimAuditBadge(audit: audit, baseFontSize: baseFontSize)
                }
                if !message.notes.isEmpty {
                    VStack(alignment: .leading, spacing: 3) {
                        ForEach(Array(message.notes.enumerated()), id: \.offset) { _, note in
                            HStack(alignment: .firstTextBaseline, spacing: 5) {
                                Image(systemName: "arrow.triangle.2.circlepath").font(.system(size: 9.5)).foregroundStyle(Theme.mutedText)
                                Text(note).font(AssistantTypography.bodyFont(size: max(9.5, baseFontSize - 1.5))).foregroundStyle(Theme.mutedText).fixedSize(horizontal: false, vertical: true)
                            }.padding(.horizontal, 4)
                        }
                    }
                }
                ForEach(message.figures) { AssistantFigureCard(figure: $0, baseFontSize: baseFontSize) }
                ForEach(Array(message.proposals.enumerated()), id: \.offset) { AssistantProposalCard(proposal: $1, messageID: message.id, index: $0, baseFontSize: baseFontSize) }
                ForEach(Array(message.namesProposals.enumerated()), id: \.offset) { AssistantNamesCard(proposal: $1, messageID: message.id, index: $0, baseFontSize: baseFontSize) }
                ForEach(Array(message.constraintProposals.enumerated()), id: \.offset) { AssistantConstraintsCard(proposal: $1, messageID: message.id, index: $0, baseFontSize: baseFontSize) }
                ForEach(Array(message.interpretations.enumerated()), id: \.offset) { AssistantInterpretationCard(proposal: $1, messageID: message.id, index: $0, baseFontSize: baseFontSize) }
                ForEach(Array(message.openings.enumerated()), id: \.offset) { AssistantOpeningCard(opening: $1, messageID: message.id, index: $0, baseFontSize: baseFontSize) }
                ForEach(Array(message.saves.enumerated()), id: \.offset) { AssistantSaveCard(messageID: message.id, index: $0, save: $1, baseFontSize: baseFontSize) }
                ForEach(Array(message.fits.enumerated()), id: \.offset) { AssistantFitRow(fit: $1, baseFontSize: baseFontSize) }
                hoverFooter
            }
            .frame(maxWidth: .infinity, alignment: message.role == .user ? .trailing : .leading)
            .onHover { hovered = $0 }.accessibilityElement(children: .contain)
            .accessibilityLabel(message.role == .user ? L.text("You", "你的提问") : L.text("AI assistant", "AI 助手"))
        }
    }

    @ViewBuilder private var hoverFooter: some View {
        if message.role == .assistant && !isStreaming && !message.text.isEmpty {
            HStack(spacing: 10) {
                Button {
                    onCopy(message.text); justCopied = true
                    Task { try? await Task.sleep(for: .seconds(1.5)); justCopied = false }
                } label: {
                    Label(justCopied ? L.text("Copied", "已复制") : L.text("Copy", "复制"), systemImage: justCopied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 10.5)).foregroundStyle(justCopied ? Theme.good : Theme.mutedText)
                }.buttonStyle(.borderless).opacity(hovered || justCopied ? 1 : 0)
                if isLastAssistant, !chat.sending, let onRegenerate {
                    Button(action: onRegenerate) { Label(L.text("Regenerate", "重新生成"), systemImage: "arrow.clockwise").font(.system(size: 10.5)).foregroundStyle(Theme.mutedText) }
                        .buttonStyle(.borderless).opacity(hovered ? 1 : 0)
                }
                Spacer()
            }.frame(height: 16).animation(.easeOut(duration: 0.12), value: hovered)
        } else if message.role == .user && !chat.sending, let onEditUser {
            HStack(spacing: 8) {
                Spacer()
                Button(action: onEditUser) { Label(L.text("Edit", "编辑"), systemImage: "pencil").font(.system(size: 10.5)).foregroundStyle(Theme.mutedText) }
                    .buttonStyle(.borderless).opacity(hovered ? 1 : 0)
            }.frame(height: 15).animation(.easeOut(duration: 0.12), value: hovered)
        }
    }

    private var userBubble: some View {
        VStack(alignment: .trailing, spacing: 4) {
            if !message.attachments.isEmpty {
                HStack(spacing: 5) {
                    Spacer(minLength: 36)
                    ForEach(message.attachments) { att in
                        HStack(spacing: 4) {
                            if att.kind == .image, let url = att.dataURL, let img = DataURLImage.decode(url) {
                                Image(nsImage: img).resizable().aspectRatio(contentMode: .fill).frame(width: 18, height: 18).clipShape(RoundedRectangle(cornerRadius: 3))
                            } else { Image(systemName: att.kind == .image ? "photo" : "paperclip").font(.system(size: 10)).foregroundStyle(Theme.accent) }
                            Text(att.name).font(.system(size: 10.5)).foregroundStyle(Theme.mutedText).lineLimit(1).truncationMode(.middle).frame(maxWidth: 150)
                        }.padding(.horizontal, 7).padding(.vertical, 3).background(Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                }
            }
            HStack {
                Spacer(minLength: 36)
                Text(MarkdownText.inline(message.text, bodySize: baseFontSize, codeSize: max(8.5, baseFontSize - 1.5)))
                    .lineSpacing(3).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(Theme.accentWash, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(isActiveHit ? Theme.accent : Color.clear, lineWidth: 1.5))
                    .contextMenu { bubbleMenu }
            }
        }
    }

    private var assistantBubble: some View {
        Group {
            if !message.text.isEmpty {
                StreamingMarkdownText(text: message.text, isStreaming: isStreaming, zoom: zoom, highlightQuery: highlightQuery)
                    .foregroundStyle(message.failed ? Theme.critical : Theme.text)
            } else if isStreaming {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.mini)
                    Text(chat.currentActivity.isEmpty ? L.text("Thinking…", "思考中…") : chat.currentActivity)
                        .font(.system(size: max(10, baseFontSize - 1))).foregroundStyle(Theme.mutedText)
                }.padding(.vertical, 2)
            } else {
                Text(message.interrupted ? L.text("(stopped)", "（已停止）") : L.text("(no reply)", "（无回复）"))
                    .font(.system(size: baseFontSize - 1)).foregroundStyle(Theme.mutedText)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, message.failed ? 10 : 2).padding(.vertical, message.failed ? 8 : 1)
        .background(message.failed ? Theme.critical.opacity(0.09) : Color.clear, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous)
            .stroke(isActiveHit ? Theme.accent : (message.failed ? Theme.critical.opacity(0.32) : Color.clear), lineWidth: isActiveHit ? 1.5 : 1))
        .contextMenu { bubbleMenu }
    }

    @ViewBuilder private var bubbleMenu: some View {
        if message.role == .user, !chat.sending, let onEditUser { Button(L.text("Edit & resend", "编辑并重发"), action: onEditUser); Divider() }
        if isLastAssistant, message.role == .assistant, !chat.sending, let onRegenerate { Button(L.text("Regenerate reply", "重新生成回答"), action: onRegenerate); Divider() }
        if !message.text.isEmpty { Button(L.text("Copy text", "复制正文")) { onCopy(message.text) } }
        Button(L.text("Copy message", "复制此条消息")) { onCopy(message.transcriptEntry) }
        Button(L.text("Copy conversation", "复制整段对话")) { onCopy(chat.transcriptPlainText()) }
        Divider(); Button(L.text("Find in conversation…", "在对话中查找…"), action: onFind)
    }
}

// MARK: - Reasoning & steps

struct AssistantReasoningRow: View {
    @Environment(AppModel.self) private var app
    let reasoning: String, zoom: Double; var autoExpand = false; @State private var expanded = false
    private var isExpanded: Bool { expanded || autoExpand }; private var L: Language { app.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button { expanded.toggle() } label: {
                HStack(spacing: 6) {
                    Image(systemName: "brain").font(.system(size: 10)).foregroundStyle(Theme.accent)
                    Text(L.text("Reasoning", "思考过程")).font(.system(size: max(9.5, 11 + CGFloat(zoom)), weight: .medium)).foregroundStyle(Theme.mutedText)
                    Text("(\(reasoning.count) \(L.text("chars", "字")))").font(.system(size: 10).monospacedDigit()).foregroundStyle(Theme.mutedText.opacity(0.75))
                    Spacer(minLength: 0); Image(systemName: isExpanded ? "chevron.down" : "chevron.right").font(.system(size: 9, weight: .semibold)).foregroundStyle(Theme.mutedText)
                }.padding(.horizontal, 8).padding(.vertical, 4).background(Theme.inset.opacity(0.65), in: RoundedRectangle(cornerRadius: 6, style: .continuous)).contentShape(Rectangle())
            }.buttonStyle(.plain)
            if isExpanded {
                ScrollView(.vertical, showsIndicators: true) {
                    Text(reasoning).font(AssistantTypography.bodyFont(size: max(9.5, 11 + CGFloat(zoom))))
                        .foregroundStyle(Theme.mutedText).lineSpacing(2.5).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(8)
                }.frame(maxHeight: 200).background(Theme.inset.opacity(0.45), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75))
            }
        }
    }
}

struct AssistantStepGroup: View {
    @Environment(AppModel.self) private var app
    let steps: [AssistantStep], zoom: Double, highlightQuery: String; @State private var expanded = false
    private var L: Language { app.language }
    private var hasFindHit: Bool { !highlightQuery.isEmpty && steps.contains { $0.callLine.localizedCaseInsensitiveContains(highlightQuery) || $0.output.localizedCaseInsensitiveContains(highlightQuery) } }
    private var shouldFoldByDefault: Bool { steps.count >= 4 && steps.allSatisfy { $0.completed && !$0.isError } && !hasFindHit }
    private var formattedTotal: String? { let s = steps.compactMap(\.elapsedSeconds).reduce(0, +); return s >= 0.05 ? String(format: s < 10 ? "%.1fs" : "%.0fs", s) : nil }

    var body: some View {
        if shouldFoldByDefault && !expanded {
            Button { expanded = true } label: {
                HStack(spacing: 6) {
                    Circle().fill(Theme.good).frame(width: 6.5, height: 6.5)
                    Text(L.text("Used \(steps.count) tools", "调用了 \(steps.count) 个工具")).font(.system(size: max(9.5, 11 + CGFloat(zoom)), weight: .medium)).foregroundStyle(Theme.mutedText)
                    if let dur = formattedTotal { Text("· \(dur)").font(.system(size: 10).monospacedDigit()).foregroundStyle(Theme.mutedText.opacity(0.8)) }
                    Spacer(minLength: 0); Image(systemName: "chevron.right").font(.system(size: 9, weight: .semibold)).foregroundStyle(Theme.mutedText)
                }.padding(.horizontal, 8).padding(.vertical, 4).background(Theme.inset.opacity(0.75), in: RoundedRectangle(cornerRadius: 6, style: .continuous)).contentShape(Rectangle())
            }.buttonStyle(.plain)
        } else {
            VStack(alignment: .leading, spacing: 2.5) {
                if shouldFoldByDefault {
                    Button { expanded = false } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "chevron.down").font(.system(size: 8.5, weight: .semibold))
                            Text(L.text("Hide \(steps.count) tool calls", "收起 \(steps.count) 次工具调用")).font(.system(size: 10.5))
                        }.foregroundStyle(Theme.mutedText).padding(.horizontal, 4)
                    }.buttonStyle(.plain)
                }
                ForEach(steps) { AssistantStepRow(step: $0, zoom: zoom, forceExpand: !highlightQuery.isEmpty && $0.output.localizedCaseInsensitiveContains(highlightQuery)) }
            }
        }
    }
}

struct AssistantStepRow: View {
    @Environment(AppModel.self) private var app
    let step: AssistantStep, zoom: Double; var forceExpand = false
    @State private var expanded = false; @State private var errorCollapsed = false
    private var L: Language { app.language }
    private var canExpand: Bool { !step.output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    private var showOutput: Bool { canExpand && (forceExpand || (step.isError ? !errorCollapsed : expanded)) }
    private var statusText: String { step.isError ? L.text("failed", "失败") : (step.completed ? L.text("completed", "已完成") : L.text("running", "运行中")) }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button { guard canExpand else { return }; if step.isError { errorCollapsed.toggle() } else { expanded.toggle() } } label: {
                HStack(spacing: 6) {
                    if !step.completed && !step.isError { ProgressView().controlSize(.mini).scaleEffect(0.75).frame(width: 10, height: 10) }
                    else { Circle().fill(step.isError ? Theme.critical : Theme.good).frame(width: 6.5, height: 6.5) }
                    HStack(spacing: 0) {
                        Text(step.name).foregroundStyle(Theme.text)
                        if !step.args.isEmpty { Text("(\(step.args))").foregroundStyle(Theme.mutedText) }
                    }.font(AssistantTypography.monoFont(size: max(8.5, 11 + CGFloat(zoom)))).lineLimit(1).truncationMode(.tail)
                    Spacer(minLength: 0)
                    if step.completed, let sec = step.elapsedSeconds, sec >= 0.05 {
                        Text(String(format: sec < 10 ? "%.1fs" : "%.0fs", sec)).font(.system(size: 9.5).monospacedDigit()).foregroundStyle(Theme.mutedText.opacity(0.75))
                    }
                    if canExpand { Image(systemName: showOutput ? "chevron.down" : "chevron.right").font(.system(size: 9, weight: .semibold)).foregroundStyle(Theme.mutedText) }
                }.padding(.horizontal, 8).padding(.vertical, 4).background(Theme.inset.opacity(0.8), in: RoundedRectangle(cornerRadius: 6, style: .continuous)).contentShape(Rectangle())
            }.buttonStyle(.plain).help(step.callLine).accessibilityLabel("\(step.name), \(statusText)")

            if !step.completed && !step.progress.isEmpty {
                HStack(spacing: 5) {
                    Text("↳").font(.system(size: 10)).foregroundStyle(Theme.accent)
                    Text(step.progress).font(.system(size: max(9, 10.5 + CGFloat(zoom))).monospacedDigit()).foregroundStyle(Theme.mutedText).lineLimit(1).truncationMode(.tail)
                }.padding(.leading, 18)
            }
            if showOutput {
                ScrollView(step.isError ? .vertical : [.vertical, .horizontal], showsIndicators: true) {
                    Text(step.output)
                        .font(step.isError ? AssistantTypography.bodyFont(size: max(9, 11 + CGFloat(zoom))) : AssistantTypography.monoFont(size: max(8.5, 10.5 + CGFloat(zoom))))
                        .foregroundStyle(step.isError ? Theme.critical : Theme.mutedText).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: step.isError).frame(maxWidth: .infinity, alignment: .leading).padding(8)
                }.frame(maxHeight: step.isError ? 160 : 180)
                    .background(step.isError ? Theme.critical.opacity(0.07) : Theme.inset.opacity(0.55), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(step.isError ? Theme.critical.opacity(0.32) : Theme.hairline, lineWidth: 0.75))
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
        Button { if isWarning { showDetails.toggle() } } label: {
            HStack(spacing: 4) {
                Image(systemName: isWarning ? "exclamationmark.triangle.fill" : "checkmark.seal.fill").font(.system(size: 9.5))
                if isWarning {
                    Text(L.text("\(audit.flagged.count) unverified metric(s) (\(audit.matched)/\(audit.checked) grounded)",
                                "\(audit.flagged.count) 项指标待核对（已核验 \(audit.matched)/\(audit.checked)）"))
                } else {
                    Text(L.text("Grounded (\(audit.matched)/\(audit.checked) metrics verified)",
                                "数值已核验（\(audit.matched)/\(audit.checked) 项指标匹配引擎输出）"))
                }
            }
            .font(.system(size: max(9.5, baseFontSize - 2.5), weight: .medium)).foregroundStyle(badgeColor)
            .padding(.horizontal, 7).padding(.vertical, 2.5)
            .background(badgeColor.opacity(0.11), in: Capsule()).overlay(Capsule().strokeBorder(badgeColor.opacity(0.32), lineWidth: 0.75))
        }
        .buttonStyle(.plain)
        .popover(isPresented: $showDetails, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 6) {
                Label(L.text("Quantitative Claim Audit", "数值核验详情"), systemImage: "exclamationmark.triangle.fill")
                    .font(.caption.weight(.semibold)).foregroundStyle(Theme.warning)
                if !audit.summary.isEmpty { Text(audit.summary).font(.caption).foregroundStyle(Theme.mutedText) }
                ForEach(audit.flagged) { flag in
                    HStack(alignment: .top, spacing: 6) {
                        Text("\(flag.metric)=\(flag.claimed)").font(.system(size: 11, weight: .semibold, design: .monospaced)).foregroundStyle(Theme.text)
                        Text(flag.reason).font(.caption).foregroundStyle(Theme.mutedText)
                    }
                }
            }.padding(12).frame(maxWidth: 340, alignment: .leading)
        }
        .help(audit.summary.isEmpty ? L.text("Verified against this turn's engine tool outputs", "已与本轮引擎工具输出交叉核验") : audit.summary)
    }
}

// MARK: - Confirmation cards

private struct CardActionButton: View {
    let title: String; var prominent = true, disabled = false; let action: () -> Void
    var body: some View {
        Button(action: action) {
            Text(title).font(.system(size: 11.5, weight: prominent ? .semibold : .medium)).foregroundStyle(prominent ? Theme.onAction : Theme.text)
                .padding(.horizontal, 10).padding(.vertical, 5)
                .background(prominent ? (disabled ? Theme.accentFill.opacity(0.45) : Theme.accentFill) : Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(prominent ? Color.clear : Theme.hairline, lineWidth: 0.75))
        }.buttonStyle(.plain).disabled(disabled)
    }
}

struct AssistantProposalCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantProposal, messageID: UUID, index: Int, baseFontSize: CGFloat
    private var L: Language { app.language }
    private func conf(_ raw: String) -> String {
        switch raw.lowercased() { case "high": L.text("high", "高"); case "moderate", "medium": L.text("moderate", "中"); case "low": L.text("low", "低"); default: raw }
    }
    var body: some View {
        let p = proposal
        CardShell(symbol: "checkmark.seal.fill", title: L.text("Recommended set-up", "推荐的建模设置")) {
            if !p.confidence.isEmpty {
                let c = conf(p.confidence)
                Text(L.text("conf. \(c)", "置信度 \(c)")).font(.caption2).foregroundStyle(Theme.mutedText).padding(.horizontal, 6).padding(.vertical, 2).background(Theme.inset, in: Capsule())
            }
        } content: {
            HStack(spacing: 5) {
                Text(L.text("target", "目标")).font(.caption2).foregroundStyle(Theme.mutedText)
                Text(p.target.isEmpty ? "—" : p.target).font(AssistantTypography.monoFont(size: max(10, baseFontSize - 1.5)))
                    .padding(.horizontal, 6).padding(.vertical, 2).background(Theme.inset, in: RoundedRectangle(cornerRadius: 5))
                Text(L.text("predictors", "预测变量")).font(.caption2).foregroundStyle(Theme.mutedText)
                Text("\(p.predictors.count)").font(.caption.monospacedDigit())
            }
            if !p.predictors.isEmpty { Text(p.predictors.joined(separator: ", ")).font(.caption).foregroundStyle(Theme.mutedText).lineLimit(3).fixedSize(horizontal: false, vertical: true) }
            if let bend = p.bend, let s = p.bendSummary, !s.isEmpty { statusLabel(L.text("Scan context: bend \(bend)", "扫描上下文：拐点 \(bend)"), symbol: "chart.xyaxis.line", color: Theme.mutedText) }
            if !p.reasons.isEmpty { inlineMarkdown(p.reasons, body: max(10.5, baseFontSize - 1.5), code: max(9, baseFontSize - 2.5)).lineSpacing(2.5) }
            if !p.changeIf.isEmpty { inlineMarkdown(L.text("What would change this call: ", "可能改变此判断的因素：") + p.changeIf, body: max(9.5, baseFontSize - 2), code: max(8.5, baseFontSize - 3), muted: true).lineSpacing(2) }
            ProposalFooter(carriedOut: p.carriedOut, applied: p.applied,
                           carriedText: L.text("Carried out at once (full automatic is on)", "已立即执行（全自动开启）"),
                           appliedText: L.text("Applied", "已应用"), actionTitle: L.text("Apply set-up and train", "应用设置并训练"), disabled: app.busy) {
                app.assistantChat.applyProposal(messageID: messageID, index: index, app)
            }
        }
    }
}

struct AssistantNamesCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantNamesProposal, messageID: UUID, index: Int, baseFontSize: CGFloat
    private var L: Language { app.language }
    private func basis(_ raw: String) -> String {
        switch raw { case "by markers": L.text("markers", "示踪物"); case "by library": L.text("library", "谱库"); case "contested": L.text("contested", "与示踪物分歧"); case "by assistant": L.text("assistant*", "助手推断*"); default: raw }
    }
    var body: some View {
        let np = proposal
        CardShell(symbol: "tag.fill", title: L.text("Proposed factor names", "建议的因子名称")) {
            VStack(alignment: .leading, spacing: 3) {
                ForEach(Array(np.names.enumerated()), id: \.offset) { idx, name in
                    let adj = np.adjudication.first { $0.index == idx + 1 }
                    HStack(spacing: 6) {
                        Text("F\(idx + 1)").font(.caption.monospacedDigit().weight(.semibold)).foregroundStyle(Theme.mutedText).frame(width: 24, alignment: .leading)
                        Text(adj?.starred == true ? "\(name) *" : name).font(AssistantTypography.bodyFont(size: max(10.5, baseFontSize - 1)))
                        Spacer(minLength: 4)
                        if let adj, !adj.basis.isEmpty {
                            Text(basis(adj.basis)).font(.caption2).foregroundStyle(adj.basis == "contested" ? Theme.warning : (adj.starred ? Theme.mutedText : Theme.good))
                                .padding(.horizontal, 5).padding(.vertical, 1.5).background(Theme.inset, in: Capsule())
                        }
                    }
                }
            }
            if !np.reasons.isEmpty { inlineMarkdown(np.reasons, body: max(10, baseFontSize - 1.5), code: max(9, baseFontSize - 2.5), muted: true) }
            ProposalFooter(carriedOut: np.carriedOut, applied: np.applied, error: np.applyError,
                           carriedText: L.text("Applied automatically (full automatic is on)", "已自动应用（全自动开启）"),
                           appliedText: L.text("Names applied", "已应用因子名称"), actionTitle: L.text("Apply factor names", "应用因子名称")) {
                app.assistantChat.applyNames(messageID: messageID, index: index, app)
            }
        }
    }
}

struct AssistantConstraintsCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantConstraintsProposal, messageID: UUID, index: Int, baseFontSize: CGFloat
    private var L: Language { app.language }
    var body: some View {
        let cp = proposal
        CardShell(symbol: "lock.shield", title: L.text("Proposed profile constraints", "建议的源谱约束")) {
            Text("a = \(String(format: "%g", cp.aValue))").font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText)
                .padding(.horizontal, 6).padding(.vertical, 2).background(Theme.inset, in: Capsule())
        } content: {
            if !cp.spec.isEmpty {
                Text(cp.spec).font(AssistantTypography.monoFont(size: max(9.5, baseFontSize - 2))).textSelection(.enabled)
                    .padding(6).frame(maxWidth: .infinity, alignment: .leading).background(Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            if !cp.reasons.isEmpty { inlineMarkdown(cp.reasons, body: max(10, baseFontSize - 1.5), code: max(9, baseFontSize - 2.5), muted: true) }
            ProposalFooter(carriedOut: false, applied: cp.applied, carriedText: "",
                           appliedText: L.text("Staged in the model form (not started automatically)", "已填入建模设置（未自动运行）"),
                           actionTitle: L.text("Stage in the model form", "填入建模设置")) {
                app.assistantChat.applyConstraints(messageID: messageID, index: index, app)
            }
        }
    }
}

struct AssistantInterpretationCard: View {
    @Environment(AppModel.self) private var app
    let proposal: AssistantInterpretationProposal, messageID: UUID, index: Int, baseFontSize: CGFloat
    @State private var expanded = false
    private var L: Language { app.language }
    var body: some View {
        let ip = proposal
        CardShell(symbol: "doc.richtext", title: L.text("Report interpretation", "报告结果解读")) {
            Button(expanded ? L.text("Hide preview", "收起预览") : L.text("Preview", "预览全文")) { expanded.toggle() }.controlSize(.mini)
        } content: {
            if expanded {
                ScrollView(.vertical, showsIndicators: true) {
                    Text(ip.text).font(AssistantTypography.bodyFont(size: max(10, baseFontSize - 1.5))).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true).frame(maxWidth: .infinity, alignment: .leading).padding(8)
                }.frame(maxHeight: 180).background(Theme.inset.opacity(0.6), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            } else {
                Text(ip.text).font(AssistantTypography.bodyFont(size: max(10, baseFontSize - 1.5))).foregroundStyle(Theme.mutedText).lineLimit(3).fixedSize(horizontal: false, vertical: true)
            }
            Text(L.text("Marked AI-generated in the report; verify before citing.", "报告中会标注为 AI 生成，引用前请核验。")).font(.caption2).foregroundStyle(Theme.mutedText)
            ProposalFooter(carriedOut: ip.carriedOut, applied: ip.applied, error: ip.applyError,
                           carriedText: L.text("Written into report (full automatic is on)", "已写入报告（全自动开启）"),
                           appliedText: L.text("Written into report", "已写入报告"), actionTitle: L.text("Write into the report", "写入报告"),
                           trailingApplied: AnyView(Button(L.text("Open Report", "打开报告")) { app.panel = .report }.controlSize(.mini))) {
                app.assistantChat.applyInterpretation(messageID: messageID, index: index, app)
            }
        }
    }
}

struct AssistantOpeningCard: View {
    @Environment(AppModel.self) private var app
    let opening: AssistantOpening, messageID: UUID, index: Int, baseFontSize: CGFloat
    private var L: Language { app.language }
    var body: some View {
        let o = opening
        CardShell(symbol: "doc.text.magnifyingglass", title: L.text("Open a result file", "打开结果文件")) {
            Text((o.path as NSString).lastPathComponent).font(.caption).lineLimit(2).truncationMode(.middle).help(o.path)
            if !o.reasons.isEmpty { inlineMarkdown(o.reasons, body: max(10.5, baseFontSize - 1.5), code: max(9, baseFontSize - 2.5)).lineSpacing(2.5) }
            ProposalFooter(carriedOut: o.carriedOut, applied: o.applied, error: o.openError,
                           carriedText: L.text("Opened at once (full automatic is on)", "已立即打开（全自动开启）"),
                           appliedText: L.text("Opened", "已打开"), actionTitle: L.text("Open results", "打开结果"), padTop: false) {
                app.assistantChat.applyOpening(messageID: messageID, index: index, path: o.path, app)
            }
        }
    }
}

struct AssistantSaveCard: View {
    @Environment(AppModel.self) private var app
    let messageID: UUID, index: Int, save: AssistantSave, baseFontSize: CGFloat
    @State private var failure: String?; @State private var saving = false
    private var chat: ChatModel { app.assistantChat }; private var L: Language { app.language }

    var body: some View {
        let revealTarget = save.savedFolder.isEmpty ? save.autoFolder : save.savedFolder, errText = failure ?? save.saveError, inFlight = saving || save.isSaving
        CardShell(symbol: "square.and.arrow.down", title: L.text("Save what is on screen", "保存当前结果")) {
            if inFlight { ProgressView().controlSize(.mini) }
        } content: {
            Text(L.text("To save: ", "待保存：") + itemsLine).font(.caption).fixedSize(horizontal: false, vertical: true)
            if !save.reasons.isEmpty { inlineMarkdown(save.reasons, body: max(10, baseFontSize - 2), code: max(8.5, baseFontSize - 3), muted: true) }
            if let errText {
                Text(errText).font(.caption2).foregroundStyle(Theme.critical).fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 6) {
                    if save.carriedOut && !save.autoFolder.isEmpty { CardActionButton(title: L.text("Retry", "重试"), prominent: false) { chat.retryAutoSave(messageID: messageID, index: index, app) } }
                    CardActionButton(title: L.text("Choose folder…", "另选文件夹…"), prominent: false) { chooseFolder() }
                }
            } else if inFlight {
                statusLabel(L.text("Saving files…", "正在保存文件…"), symbol: "arrow.down.circle", color: Theme.mutedText)
            } else if save.applied {
                if let note = save.savedNote { Text(note).font(.caption2).foregroundStyle(Theme.good).fixedSize(horizontal: false, vertical: true) }
                HStack(spacing: 8) {
                    statusLabel(save.carriedOut ? L.text("Saved automatically", "已自动保存") : L.text("Saved", "已保存"), symbol: save.carriedOut ? "bolt.fill" : "checkmark.circle.fill")
                    Spacer(minLength: 4)
                    if !revealTarget.isEmpty { Button(L.text("Reveal in Finder", "在访达中显示")) { revealInFinder(revealTarget) }.controlSize(.mini) }
                }
            } else { CardActionButton(title: L.text("Choose a folder and save…", "选择文件夹并保存…"), disabled: inFlight) { chooseFolder() } }
        }
    }

    private var itemsLine: String {
        let map = ["report": ("the report", "报告"), "data": ("the tables", "数据表"), "figures": ("the figures", "图"),
                   "results": ("the results file", "结果文件"), "script": ("the script", "脚本"), "session": ("the session", "会话文件")]
        return save.items.map { map[$0].map { L.text($0.0, $0.1) } ?? $0 }.joined(separator: app.language == .chinese ? "、" : ", ")
    }

    private func chooseFolder() {
        let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true; p.prompt = L.text("Save here", "保存到此")
        guard p.runModal() == .OK, let url = p.url else { return }
        saving = true; failure = nil
        Task {
            do {
                let written = try await chat.saveItems(save, folder: url.path, app: app), names = written.map { ($0 as NSString).lastPathComponent }
                let note = names.isEmpty ? L.text("Saved.", "已保存。") : L.text("Wrote \(names.joined(separator: ", ")).", "已写出 \(names.joined(separator: "、"))。")
                chat.recordSaveReceipt(messageID: messageID, index: index, folder: url.path, writtenCount: written.count, note: note, app: app)
            } catch { failure = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription }
            saving = false
        }
    }
}

// MARK: - Result receipt & figure

struct AssistantFitRow: View {
    @Environment(AppModel.self) private var app
    let fit: AssistantFit, baseFontSize: CGFloat
    private var chat: ChatModel { app.assistantChat }; private var L: Language { app.language }
    var body: some View {
        let active = chat.isActive(fit, app)
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .top, spacing: 6) {
                Label((active ? L.text("Active results: ", "当前结果：") : L.text("Results (not active): ", "结果（非当前）：")) + (fit.path as NSString).lastPathComponent,
                      systemImage: active ? "checkmark.circle.fill" : "shippingbox")
                    .font(AssistantTypography.bodyFont(size: max(10, baseFontSize - 1.5)))
                    .foregroundStyle(active ? Theme.good : Theme.mutedText).lineLimit(2).truncationMode(.middle).help(fit.path)
                Spacer(minLength: 4)
                Button { revealInFinder(fit.path) } label: { Image(systemName: "magnifyingglass").font(.system(size: 10.5)).foregroundStyle(Theme.mutedText) }
                    .buttonStyle(.borderless).helpAndLabel(L.text("Reveal in Finder", "在访达中显示"))
            }
            HStack(spacing: 6) {
                if !active { Button(L.text("Make active", "设为当前结果")) { chat.makeFitActive(fit, app) }.controlSize(.mini) }
                else if fit.isRunArchive { Button(L.text("Open run steps", "打开运行步骤")) { app.panel = .pdp }.controlSize(.mini) }
                else { Button(L.text("Open series", "打开序列")) { app.panel = .normalise }.controlSize(.mini) }
            }
        }.padding(9).frame(maxWidth: .infinity, alignment: .leading).assistantCard()
    }
}

struct AssistantFigureCard: View {
    @Environment(AppModel.self) private var app
    let figure: AssistantFigure, baseFontSize: CGFloat
    @State private var showPreview = false
    private var L: Language { app.language }
    private var diskImage: NSImage? { figure.dataURL.isEmpty ? figure.path.flatMap { $0.isEmpty ? nil : NSImage(contentsOfFile: $0) } : nil }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "photo").font(.system(size: 11)).foregroundStyle(Theme.accent)
                Text(figure.title).font(.system(size: max(10.5, baseFontSize - 1.5), weight: .semibold)).lineLimit(1).truncationMode(.tail)
                Spacer(minLength: 4)
                if let path = figure.path, !path.isEmpty {
                    Button { revealInFinder(path) } label: { Image(systemName: "folder").font(.system(size: 10.5)).foregroundStyle(Theme.mutedText) }
                        .buttonStyle(.borderless).helpAndLabel(L.text("Reveal in Finder", "在访达中显示"))
                }
                Button { showPreview = true } label: { Image(systemName: "arrow.up.left.and.arrow.down.right").font(.system(size: 10.5)).foregroundStyle(Theme.mutedText) }
                    .buttonStyle(.borderless).helpAndLabel(L.text("Inspect figure", "查看大图"))
            }
            Button { showPreview = true } label: {
                figureContent.frame(maxWidth: .infinity).frame(maxHeight: 220)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .padding(4)
                    .background(Theme.inset, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75))
            }.buttonStyle(.plain).help(L.text("Click to inspect full figure", "点击查看大图"))
        }
        .padding(9).frame(maxWidth: .infinity, alignment: .leading).assistantCard()
        .sheet(isPresented: $showPreview) {
            VStack(spacing: 12) {
                HStack {
                    Text(figure.title).font(.headline); Spacer()
                    if let path = figure.path, !path.isEmpty { Button(L.text("Reveal in Finder", "在访达中显示")) { revealInFinder(path) }.controlSize(.small) }
                    Button(L.text("Close", "关闭")) { showPreview = false }.controlSize(.small)
                }
                figureContent.frame(minWidth: 520, maxWidth: 920, minHeight: 360, maxHeight: 680).background(Color.white, in: RoundedRectangle(cornerRadius: 8))
            }.padding(16)
        }
    }

    @ViewBuilder private var figureContent: some View {
        if !figure.dataURL.isEmpty { DataURLImage(dataURL: figure.dataURL) }
        else if let img = diskImage { Image(nsImage: img).resizable().aspectRatio(contentMode: .fit) }
        else { Text(L.text("Figure preview unavailable", "图像预览不可用")).font(.caption).foregroundStyle(Theme.mutedText).padding(16) }
    }
}

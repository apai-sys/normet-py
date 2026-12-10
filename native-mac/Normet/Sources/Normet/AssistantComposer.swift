import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - AppKit composer (visual-line history, undo-safe Tab completion, Shift+Return newline)

private final class ComposerNSTextView: NSTextView {
    var placeholderText = "" { didSet { if placeholderText != oldValue { needsDisplay = true } } }
    var isSuggestionPlaceholder = false { didSet { if isSuggestionPlaceholder != oldValue { needsDisplay = true } } }
    var onFocusChange: ((Bool) -> Void)?
    var onPasteImage: ((NSImage) -> Void)?

    override func paste(_ sender: Any?) {
        let pb = NSPasteboard.general
        if pb.string(forType: .string)?.isEmpty != false, let img = NSImage(pasteboard: pb) { onPasteImage?(img); return }
        super.paste(sender)
    }
    override func becomeFirstResponder() -> Bool { let ok = super.becomeFirstResponder(); if ok { onFocusChange?(true) }; return ok }
    override func resignFirstResponder() -> Bool { let ok = super.resignFirstResponder(); if ok { onFocusChange?(false) }; return ok }
    override func didChangeText() { super.didChangeText(); needsDisplay = true }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard string.isEmpty, !placeholderText.isEmpty else { return }
        let f = font ?? AssistantTypography.bodyNSFont(size: NSFont.systemFontSize)
        let style = NSMutableParagraphStyle(); style.lineBreakMode = .byWordWrapping; style.lineSpacing = 1.5
        let inset = textContainerInset, pad = textContainer?.lineFragmentPadding ?? 5
        let rect = NSRect(x: inset.width + pad, y: inset.height,
                          width: max(20, bounds.width - 2 * (inset.width + pad)), height: max(16, bounds.height - 2 * inset.height))
        let attr = NSMutableAttributedString()
        if isSuggestionPlaceholder {
            attr.append(NSAttributedString(string: "⇥ ", attributes: [.font: f, .foregroundColor: NSColor.tertiaryLabelColor, .paragraphStyle: style]))
        }
        attr.append(NSAttributedString(string: placeholderText, attributes: [.font: f, .foregroundColor: NSColor.secondaryLabelColor.withAlphaComponent(0.75), .paragraphStyle: style]))
        attr.draw(with: rect, options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine])
    }
}

private struct AssistantComposerInput: NSViewRepresentable {
    @Binding var text: String
    let placeholder, suggestion, accessibilityTitle: String
    let fontSize: CGFloat, focusTrigger: Int
    let onFocusChange: (Bool) -> Void
    let onHistory: (Bool) -> String?
    let onTypedEdit, onSubmit, onCancel: () -> Void
    let onPasteImage: (NSImage) -> Void
    let hasSlashMenu: Bool
    let onSlashMove: (Int) -> Void
    let onSlashAccept: () -> Void

    private static let insetX: CGFloat = 4, insetY: CGFloat = 6, linePad: CGFloat = 5
    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView(frame: NSRect(x: 0, y: 0, width: 280, height: 36))
        scroll.drawsBackground = false; scroll.borderType = .noBorder; scroll.scrollerStyle = .overlay
        scroll.hasVerticalScroller = true; scroll.hasHorizontalScroller = false; scroll.autohidesScrollers = true
        let tv = ComposerNSTextView(frame: scroll.contentView.bounds)
        tv.isRichText = false; tv.importsGraphics = false; tv.allowsUndo = true
        tv.isAutomaticQuoteSubstitutionEnabled = false; tv.isAutomaticDashSubstitutionEnabled = false
        tv.drawsBackground = false; tv.textColor = .labelColor; tv.insertionPointColor = .controlAccentColor
        tv.textContainerInset = NSSize(width: Self.insetX, height: Self.insetY)
        tv.minSize = .zero; tv.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        tv.isVerticallyResizable = true; tv.isHorizontallyResizable = false; tv.autoresizingMask = [.width]
        tv.textContainer?.lineFragmentPadding = Self.linePad; tv.textContainer?.widthTracksTextView = true
        tv.textContainer?.containerSize = NSSize(width: scroll.contentView.bounds.width, height: CGFloat.greatestFiniteMagnitude)
        tv.delegate = context.coordinator
        tv.onFocusChange = { f in DispatchQueue.main.async { context.coordinator.parent.onFocusChange(f) } }
        tv.onPasteImage = { img in DispatchQueue.main.async { context.coordinator.parent.onPasteImage(img) } }
        scroll.documentView = tv; context.coordinator.textView = tv
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        context.coordinator.parent = self
        guard let tv = context.coordinator.textView else { return }
        if tv.string != text {
            context.coordinator.programmaticChange = true; tv.string = text
            tv.setSelectedRange(NSRange(location: (text as NSString).length, length: 0))
            context.coordinator.programmaticChange = false
        }
        let targetFont = AssistantTypography.bodyNSFont(size: fontSize)
        if tv.font != targetFont { tv.font = targetFont }
        let activeSuggestion = suggestion.trimmingCharacters(in: .whitespacesAndNewlines)
        tv.isSuggestionPlaceholder = !activeSuggestion.isEmpty
        tv.placeholderText = activeSuggestion.isEmpty ? placeholder : activeSuggestion
        tv.setAccessibilityLabel(accessibilityTitle); tv.setAccessibilityPlaceholderValue(tv.placeholderText)
        if context.coordinator.lastFocusTrigger != focusTrigger {
            context.coordinator.lastFocusTrigger = focusTrigger
            DispatchQueue.main.async { tv.window?.makeFirstResponder(tv) }
        }
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSScrollView, context: Context) -> CGSize? {
        let width = max(80, proposal.width ?? 280)
        let activeSuggestion = suggestion.trimmingCharacters(in: .whitespacesAndNewlines)
        let isSug = !activeSuggestion.isEmpty
        return CGSize(width: width, height: Self.pureHeight(
            text: text, placeholder: isSug ? activeSuggestion : placeholder, isSuggestion: isSug, fontSize: fontSize, width: width))
    }

    static func pureHeight(text: String, placeholder: String, isSuggestion: Bool, fontSize: CGFloat, width: CGFloat) -> CGFloat {
        let font = AssistantTypography.bodyNSFont(size: fontSize)
        let lineH = ceil(font.ascender - font.descender + font.leading) + 3
        let insetH = insetY * 2 + 4, minH = lineH + insetH, maxH = lineH * 6 + insetH
        let textW = max(40, width - 2 * (insetX + linePad))
        let measuredH: CGFloat
        if text.isEmpty {
            // Strictly 1-line tall when empty so dynamic suggestions never shake the transcript.
            measuredH = lineH
        } else {
            let sample = text.hasSuffix("\n") ? (text + " ") : text
            let style = NSMutableParagraphStyle(); style.lineBreakMode = .byWordWrapping
            let rect = (sample as NSString).boundingRect(with: NSSize(width: textW, height: maxH), options: [.usesLineFragmentOrigin],
                                                         attributes: [.font: font, .paragraphStyle: style])
            measuredH = max(lineH, ceil(rect.height))
        }
        return min(maxH, max(minH, measuredH + insetH))
    }

    @MainActor final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: AssistantComposerInput
        weak var textView: ComposerNSTextView?
        var programmaticChange = false, lastFocusTrigger = 0
        init(_ parent: AssistantComposerInput) { self.parent = parent }

        func textDidChange(_ notification: Notification) {
            guard let tv = textView, !programmaticChange else { return }
            parent.text = tv.string; parent.onTypedEdit()
        }

        func textView(_ textView: NSTextView, doCommandBy sel: Selector) -> Bool {
            if textView.hasMarkedText() { return false }
            if sel == #selector(NSResponder.insertTab(_:)) {
                if parent.hasSlashMenu { parent.onSlashAccept(); return true }
                let cur = textView.string.trimmingCharacters(in: .whitespacesAndNewlines)
                let offer = parent.suggestion.trimmingCharacters(in: .whitespacesAndNewlines)
                if cur.isEmpty, !offer.isEmpty { applyUndoableString(offer, to: textView); return true }
                return false
            }
            if sel == #selector(NSResponder.cancelOperation(_:)) { parent.onCancel(); return true }
            if sel == #selector(NSResponder.moveUp(_:)) || sel == #selector(NSResponder.moveDown(_:)) {
                let up = sel == #selector(NSResponder.moveUp(_:))
                if parent.hasSlashMenu { parent.onSlashMove(up ? -1 : 1); return true }
                let range = textView.selectedRange()
                if range.length == 0 && isOnVisualEdge(textView, at: range.location, first: up), let hist = parent.onHistory(up) {
                    applyUndoableString(hist, to: textView); return true
                }
                return false
            }
            if sel == #selector(NSResponder.insertNewline(_:)) {
                let flags = NSApp.currentEvent?.modifierFlags ?? []
                if flags.contains(.shift) || flags.contains(.option) { textView.insertNewlineIgnoringFieldEditor(nil); return true }
                if parent.hasSlashMenu { parent.onSlashAccept() } else { parent.onSubmit() }
                return true
            }
            return false
        }

        private func applyUndoableString(_ value: String, to tv: NSTextView) {
            let full = NSRange(location: 0, length: (tv.string as NSString).length)
            programmaticChange = true
            if tv.shouldChangeText(in: full, replacementString: value) { tv.replaceCharacters(in: full, with: value); tv.didChangeText() }
            else { tv.string = value }
            tv.setSelectedRange(NSRange(location: (value as NSString).length, length: 0))
            parent.text = value; programmaticChange = false
        }

        private func isOnVisualEdge(_ tv: NSTextView, at location: Int, first: Bool) -> Bool {
            let ns = tv.string as NSString
            if ns.length == 0 { return true }
            guard let lm = tv.layoutManager, let tc = tv.textContainer else {
                let slice = first ? ns.substring(to: min(location, ns.length)) : ns.substring(from: min(location, ns.length))
                return !slice.contains("\n")
            }
            lm.ensureLayout(for: tc)
            let clamped = min(max(0, location), ns.length)
            if first {
                let firstRect = lm.lineFragmentUsedRect(forGlyphAt: 0, effectiveRange: nil)
                if clamped == ns.length, ns.hasSuffix("\n") { return lm.extraLineFragmentRect.minY <= firstRect.minY + 1 }
                return lm.lineFragmentUsedRect(forGlyphAt: lm.glyphIndexForCharacter(at: min(clamped, ns.length - 1)), effectiveRange: nil).minY <= firstRect.minY + 1
            }
            if clamped == ns.length { return true }
            let lastRect = ns.hasSuffix("\n") ? lm.extraLineFragmentRect
                : lm.lineFragmentUsedRect(forGlyphAt: lm.glyphIndexForCharacter(at: ns.length - 1), effectiveRange: nil)
            return lm.lineFragmentUsedRect(forGlyphAt: lm.glyphIndexForCharacter(at: clamped), effectiveRange: nil).maxY >= lastRect.maxY - 1
        }
    }
}

// MARK: - Working clock & composer card

private struct ComposerWorkingClock: View {
    let started: Date, activity: String
    var body: some View {
        TimelineView(.periodic(from: started, by: 1.0)) { tl in
            let s = max(0, Int(tl.date.timeIntervalSince(started)))
            HStack(spacing: 5) {
                ProgressView().controlSize(.mini)
                Text(activity).lineLimit(1).truncationMode(.middle)
                if s > 0 { Text("· \(s < 60 ? "\(s)s" : "\(s / 60)m \(s % 60)s")").monospacedDigit() }
            }.font(.system(size: 10.5)).foregroundStyle(Theme.mutedText)
        }
    }
}

struct AssistantComposerCard: View {
    @Environment(AppModel.self) private var app
    let chat: ChatModel, focusTrigger: Int, onSend: () -> Void
    var onSelectSlashCommand: ((AssistantSlashCommand) -> Void)? = nil

    @State private var composerFocused = false; @State private var dropTargeted = false; @State private var slashIndex = 0
    private var L: Language { app.language }
    private var baseFontSize: CGFloat { max(9, 13 + CGFloat(chat.textZoom)) }
    private var slashMatches: [AssistantSlashCommand] { Array(AssistantSlashCommand.matching(chat.draft).prefix(7)) }

    private func acceptSlashCommand(_ cmd: AssistantSlashCommand) {
        slashIndex = 0
        if let onSelectSlashCommand { onSelectSlashCommand(cmd) }
        else { chat.draft = AssistantSlashCommand.expand(cmd.id, lang: app.language).prompt }
    }

    private var sendDisabledReason: String? {
        if !app.isConnected { return L.text("Engine is not connected", "引擎尚未连接") }
        if chat.provider == nil { return L.text("Select an agent or provider above", "请先在上方选择智能体或模型提供方") }
        if chat.provider?.kind == "api" && chat.model.trimmingCharacters(in: .whitespaces).isEmpty {
            return L.text("Choose or type a model name first", "请先选择或输入模型名称")
        }
        if chat.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && chat.pendingAttachments.isEmpty {
            return L.text("Type a question (or press Tab to accept the suggestion)", "输入问题（或按 Tab 接受建议）")
        }
        return nil
    }
    private var canSend: Bool { sendDisabledReason == nil }

    var body: some View {
        let suggestion = chat.suggestedPrompt(app), matches = slashMatches
        VStack(spacing: 0) {
            if !matches.isEmpty && !chat.sending { slashPicker(matches).padding(.horizontal, 12).padding(.top, 8) }
            if app.table != nil && matches.isEmpty { quickWorkflowStrip.padding(.horizontal, 12).padding(.top, 6) }
            VStack(spacing: 4) {
                if !chat.pendingAttachments.isEmpty { attachmentChipsBar.padding(.horizontal, 10).padding(.top, 7) }
                AssistantComposerInput(
                    text: Binding(get: { chat.draft }, set: { chat.draft = $0 }),
                    placeholder: L.text("Message or type / for commands…", "发消息，或输入 / 调用快捷指令…"),
                    suggestion: suggestion, accessibilityTitle: L.text("Message the AI assistant", "向 AI 助手发送消息"),
                    fontSize: baseFontSize, focusTrigger: focusTrigger,
                    onFocusChange: { if composerFocused != $0 { composerFocused = $0 } },
                    onHistory: { chat.historyStep(up: $0, currentDraft: chat.draft) },
                    onTypedEdit: { chat.resetHistoryNavigation() },
                    onSubmit: { if !chat.sending && canSend { onSend() } },
                    onCancel: { if chat.sending { chat.stop(app) } else if !matches.isEmpty { chat.draft = "" } },
                    onPasteImage: { chat.addPastedImage($0) },
                    hasSlashMenu: !matches.isEmpty && !chat.sending,
                    onSlashMove: { guard !matches.isEmpty else { return }; slashIndex = (slashIndex + $0 + matches.count) % matches.count },
                    onSlashAccept: { guard !matches.isEmpty else { return }; acceptSlashCommand(matches[min(max(0, slashIndex), matches.count - 1)]) }
                )
                .onChange(of: chat.draft) { _, _ in slashIndex = 0 }
                .padding(.horizontal, 6).padding(.top, 4)
                .help(L.text("Return to send · Shift+Return for new line · / for commands · Tab fills suggestion · ⌘V pastes screenshot · ↑/↓ history · Esc stops",
                             "回车发送 · Shift+回车换行 · 输入 / 唤起指令 · Tab 补全建议 · ⌘V 可粘贴截图 · ↑/↓ 历史输入 · Esc 停止"))

                HStack(spacing: 6) {
                    Button { pickAttachment() } label: {
                        Image(systemName: "paperclip").font(.system(size: 11.5)).foregroundStyle(Theme.mutedText).frame(width: 22, height: 22).contentShape(Rectangle())
                    }.buttonStyle(.borderless).disabled(chat.sending).helpAndLabel(L.text("Attach data file, results, or image…", "添加数据文件、结果或图片…"))
                    composerFooterStatus.frame(height: 18, alignment: .leading)
                    Spacer(minLength: 4)
                    if chat.sending {
                        Button { chat.stop(app) } label: {
                            Image(systemName: "stop.fill").font(.system(size: 10, weight: .bold)).foregroundStyle(Theme.critical)
                                .frame(width: 26, height: 26).background(Theme.critical.opacity(0.14), in: Circle())
                                .overlay(Circle().stroke(Theme.critical.opacity(0.35), lineWidth: 1))
                        }.buttonStyle(.plain).helpAndLabel(L.text("Stop this answer (Esc)", "停止本次回答 (Esc)"))
                    } else {
                        Button(action: onSend) {
                            Image(systemName: "arrow.up").font(.system(size: 12, weight: .bold))
                                .foregroundStyle(canSend ? Theme.onAction : Theme.mutedText)
                                .frame(width: 26, height: 26)
                                .background(canSend ? Theme.accentFill : Theme.hairline.opacity(0.7), in: Circle())
                        }.buttonStyle(.plain).disabled(!canSend).helpAndLabel(sendDisabledReason ?? L.text("Send (Return)", "发送 (回车)"))
                    }
                }.padding(.horizontal, 10).padding(.bottom, 7)
            }
            .background(Theme.inset, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(dropTargeted || composerFocused ? Theme.accent : Theme.hairline, lineWidth: dropTargeted ? 1.75 : 1).allowsHitTesting(false))
            .onDrop(of: [.fileURL], isTargeted: $dropTargeted) { handleFileDrop($0) }
            .padding(.horizontal, 12).padding(.vertical, 8)
        }.frame(maxWidth: 820).frame(maxWidth: .infinity).background(Theme.card)
    }

    private var quickWorkflowCommands: [AssistantSlashCommand] {
        let ids = (app.runArchive != nil || app.normalisedPath != nil)
            ? ["/diagnose", "/mediation", "/eiv", "/decompose", "/publish"]
            : ["/inspect", "/setup", "/train", "/figure"]
        return ids.compactMap { id in AssistantSlashCommand.all.first { $0.id == id } }
    }

    private var quickWorkflowStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 5) {
                ForEach(quickWorkflowCommands) { cmd in
                    Button {
                        let (_, prompt) = AssistantSlashCommand.expand(cmd.id, lang: app.language)
                        guard !prompt.isEmpty else { return }
                        chat.draft = prompt
                        if !chat.sending && canSend { onSend() }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: cmd.symbol).font(.system(size: 9.5)).foregroundStyle(Theme.accent)
                            Text(cmd.id).font(.system(size: 10.5, weight: .medium, design: .monospaced)).foregroundStyle(Theme.text)
                        }.padding(.horizontal, 7).padding(.vertical, 3)
                            .background(Theme.inset, in: Capsule()).overlay(Capsule().strokeBorder(Theme.hairline, lineWidth: 0.75))
                    }
                    .buttonStyle(.plain).disabled(chat.sending).opacity(chat.sending ? 0.45 : 1.0)
                    .help(L.text(cmd.titleEn, cmd.titleZh))
                }
            }
        }.frame(height: 24)
    }

    private func slashPicker(_ commands: [AssistantSlashCommand]) -> some View {
        let clamped = commands.isEmpty ? 0 : min(max(0, slashIndex), commands.count - 1)
        return VStack(alignment: .leading, spacing: 2) {
            ForEach(Array(commands.enumerated()), id: \.element.id) { idx, cmd in
                let selected = idx == clamped
                Button { acceptSlashCommand(cmd) } label: {
                    HStack(spacing: 8) {
                        Image(systemName: cmd.symbol).font(.system(size: 11)).foregroundStyle(Theme.accent).frame(width: 14)
                        Text(cmd.id).font(.system(size: 11.5, weight: .semibold, design: .monospaced)).foregroundStyle(Theme.text)
                        Text(L.text(cmd.titleEn, cmd.titleZh)).font(.system(size: 11.5)).foregroundStyle(Theme.mutedText).lineLimit(1)
                        Spacer(minLength: 0)
                        if selected { Text("⏎").font(.system(size: 10)).foregroundStyle(Theme.mutedText) }
                    }
                    .padding(.horizontal, 8).padding(.vertical, 4.5)
                    .background(selected ? Theme.accentWash : Color.clear, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .contentShape(Rectangle())
                }.buttonStyle(.plain)
            }
        }
        .padding(5).background(Theme.inset, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75))
    }

    private var attachmentChipsBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(chat.pendingAttachments) { att in
                    HStack(spacing: 5) {
                        if att.kind == .image, let url = att.dataURL, let img = DataURLImage.decode(url) {
                            Image(nsImage: img).resizable().aspectRatio(contentMode: .fill)
                                .frame(width: 18, height: 18).clipShape(RoundedRectangle(cornerRadius: 3))
                        } else {
                            Image(systemName: att.kind == .image ? "photo" : "doc").font(.system(size: 10.5)).foregroundStyle(Theme.accent)
                        }
                        Text(att.name).font(.system(size: 11)).lineLimit(1).truncationMode(.middle).frame(maxWidth: 140)
                        Button { chat.removeAttachment(id: att.id) } label: {
                            Image(systemName: "xmark.circle.fill").font(.system(size: 10.5)).foregroundStyle(Theme.mutedText)
                        }.buttonStyle(.borderless).helpAndLabel(L.text("Remove attachment", "移除附件"))
                    }
                    .padding(.horizontal, 7).padding(.vertical, 3.5)
                    .background(Theme.card, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75))
                }
            }
        }
    }

    private func pickAttachment() {
        let p = NSOpenPanel()
        p.title = L.text("Attach file or image", "添加文件或图片"); p.allowsMultipleSelection = true
        p.canChooseFiles = true; p.canChooseDirectories = false
        p.allowedContentTypes = [.commaSeparatedText, .tabSeparatedText, .plainText, .png, .jpeg, .webP, .json]
            + ["xlsx", "xls", "pxp", "npz", "joblib"].compactMap { UTType(filenameExtension: $0) }
        if p.runModal() == .OK { p.urls.forEach { chat.addFileAttachment(url: $0) } }
    }

    private func handleFileDrop(_ providers: [NSItemProvider]) -> Bool {
        var accepted = false
        for prov in providers where prov.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            accepted = true
            prov.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                let url = (item as? Data).flatMap { URL(dataRepresentation: $0, relativeTo: nil) } ?? (item as? URL)
                if let url { Task { @MainActor in chat.addFileAttachment(url: url) } }
            }
        }
        return accepted
    }

    @ViewBuilder private var composerFooterStatus: some View {
        if chat.sending, let started = chat.turnStartedAt {
            ComposerWorkingClock(started: started, activity: chat.currentActivity.isEmpty ? L.text("Working…", "处理中…") : chat.currentActivity)
        } else if chat.usageIn > 0 || chat.usageOut > 0 {
            HStack(spacing: 6) {
                Text(L.text("\(chat.usageIn.formatted()) in · \(chat.usageOut.formatted()) out",
                            "\(chat.usageIn.formatted()) 输入 · \(chat.usageOut.formatted()) 输出")).monospacedDigit()
                if !chat.suggestedPrompt(app).isEmpty && chat.draft.isEmpty { Text("·"); Text(L.text("⇥ Tab", "⇥ 补全")) }
            }.font(.system(size: 10.5)).foregroundStyle(Theme.mutedText).lineLimit(1)
        } else {
            Text(L.text("⇥ Tab completes · ↑↓ history", "⇥ Tab 补全 · ↑↓ 历史"))
                .font(.system(size: 10.5)).foregroundStyle(Theme.mutedText.opacity(0.85)).lineLimit(1)
        }
    }
}

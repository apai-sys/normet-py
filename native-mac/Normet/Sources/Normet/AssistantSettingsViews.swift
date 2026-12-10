import AppKit
import SwiftUI

// MARK: - Scroll tracking

private struct BottomOffsetKey: PreferenceKey {
    static let defaultValue: CGFloat = .infinity
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = nextValue()
    }
}

/// Not `@Observable`: raw scroll geometry changes must not re-render the transcript.
private final class TranscriptScrollTracker {
    var bottomMaxY: CGFloat = 0
    var viewportHeight: CGFloat = 0
    /// Suppresses stick-to-bottom flips while a programmatic `scrollTo("bottom")` settles.
    var programmaticScrollUntil: Date = .distantPast
    /// Coalesces rapid streaming `scrollTo("bottom")` calls so SwiftUI layout never oscillates.
    var lastStreamScrollAt: Date = .distantPast
}

private struct AssistantIconTile: View {
    let symbol: String
    var size: CGFloat = 32

    var body: some View {
        Image(systemName: symbol)
            .font(.system(size: size * 0.42, weight: .semibold))
            .foregroundStyle(Theme.accent)
            .frame(width: size, height: size)
            .background(Theme.accentWash, in: RoundedRectangle(cornerRadius: size * 0.28,
                                                                style: .continuous))
    }
}

// MARK: - Assistant column

/// The conversational assistant beside the panel: a subscription CLI agent or an
/// API/local model over the bridge, push-driven streaming, scientific confirmation
/// cards, collapsible reasoning, and settings shared with the Qt dock.
struct AssistantView: View {
    let model: AppModel

    var body: some View {
        AssistantColumn().environment(model)
    }
}

private struct AssistantColumn: View {
    @Environment(AppModel.self) private var app
    @State private var showCatalogue = false
    @State private var showConnection = false
    @State private var showServerSheet = false
    @State private var showHistory = false
    @State private var showContextInspector = false
    @State private var showConsentAlert = false
    @State private var pendingConsentPrompt: String?
    @State private var showAutoAlert = false
    @State private var focusTrigger = 0
    @State private var stickToBottom = true
    @State private var scrollTracker = TranscriptScrollTracker()
    @State private var showFindBar = false
    @State private var findQuery = ""
    @State private var findHitIndex = 0
    @FocusState private var findFocused: Bool

    private var chat: ChatModel { app.assistantChat }
    private var L: Language { app.language }
    private var baseFontSize: CGFloat { max(9, 13 + CGFloat(chat.textZoom)) }

    private var activeFindQuery: String {
        showFindBar ? findQuery.trimmingCharacters(in: .whitespacesAndNewlines) : ""
    }

    private var findMatchIDs: [UUID] {
        let q = activeFindQuery.lowercased()
        guard !q.isEmpty else { return [] }
        return chat.messages.filter { m in
            m.role != .divider && m.searchableText.lowercased().contains(q)
        }.map(\.id)
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            transcript
            Divider()
            AssistantComposerCard(
                chat: chat,
                focusTrigger: focusTrigger,
                onSend: attemptSend,
                onSelectSlashCommand: { cmd in
                    if cmd.localAction == "export" {
                        chat.draft = ""
                        chat.exportMarkdown(app)
                    } else if cmd.localAction == "new" {
                        chat.draft = ""
                        confirmNewChat()
                    } else {
                        let (_, prompt) = AssistantSlashCommand.expand(cmd.id, lang: app.language)
                        chat.draft = prompt
                        focusTrigger &+= 1
                    }
                }
            )
        }
        .background(Theme.canvas)
        .foregroundStyle(Theme.text)
        .tint(Theme.accent)
        .task { await chat.loadProviders(app) }
        .onChange(of: app.info?.version) { _, _ in
            if app.isConnected && chat.providers.isEmpty {
                Task { await chat.loadProviders(app) }
            }
        }
        .task(id: chat.provider?.id) { await chat.loadModels(app) }
        .onChange(of: app.normalisedPath) { _, _ in chat.syncContext(app) }
        .onChange(of: app.runArchive) { _, _ in chat.syncContext(app) }
        .onChange(of: app.panel) { _, _ in chat.syncContext(app) }
        .onChange(of: chat.composerFocusRequest) { _, _ in focusTrigger &+= 1 }
        .onChange(of: chat.openHistoryRequest) { _, _ in showHistory = true }
        .sheet(isPresented: $showServerSheet) {
            AssistantCustomServerSheet(chat: chat)
        }
        .alert(
            L.text("Send summary readings to \(chat.provider?.label ?? "")?",
                   "允许向 \(chat.provider?.label ?? "") 发送摘要读数吗？"),
            isPresented: $showConsentAlert
        ) {
            Button(L.text("Allow for this dataset", "允许（仅当前数据集）")) {
                chat.grantDataConsent(app)
                if let pending = pendingConsentPrompt {
                    pendingConsentPrompt = nil
                    chat.draft = ""
                    chat.send(app, pending, typed: true)
                }
            }
            Button(L.text("Cancel", "取消"), role: .cancel) {
                pendingConsentPrompt = nil
            }
        } message: {
            Text(L.text(
                "The assistant sends summary readings from normet's tools to \(chat.provider?.id ?? "") (\(chat.consentHostDescription(app))): table size and span, variable names and roles, fit statistics, and result summaries — along with your messages.\n\nIt does not send the raw concentration or covariate matrices.",
                "助手将把 normet 工具读取的摘要结果发送给 \(chat.provider?.id ?? "")（\(chat.consentHostDescription(app))）：表维度与时间跨度、变量名与角色、拟合统计量、结果摘要，连同你的消息。\n\n不会发送原始浓度矩阵或协变量矩阵。"))
        }
        .alert(
            L.text("Enable Full Automatic?", "开启全自动模式？"),
            isPresented: $showAutoAlert
        ) {
            Button(L.text("Choose save folder & enable…", "选择保存文件夹并开启…")) {
                if chooseAutoSaveFolder() {
                    chat.auto = true
                    chat.setMode(app)
                    chat.saveSettings(app, ["auto": .bool(true)])
                    chat.appendSystemNote(L.text(
                        "Full automatic enabled — deliverables will save into \(chat.saveFolder).",
                        "已开启全自动模式——输出文件将自动保存到 \(chat.saveFolder)。"))
                }
            }
            Button(L.text("Use default folder & enable", "使用默认文件夹并开启")) {
                chat.auto = true
                chat.setMode(app)
                chat.saveSettings(app, ["auto": .bool(true)])
                let target = chat.saveFolder.isEmpty
                    ? L.text("normet-auto/ beside the data (or Documents/normet/normet-auto)",
                             "数据旁的 normet-auto/（或 Documents/normet/normet-auto）")
                    : chat.saveFolder
                chat.appendSystemNote(L.text(
                    "Full automatic enabled — deliverables will save into \(target).",
                    "已开启全自动模式——输出文件将自动保存到 \(target)。"))
            }
            Button(L.text("Cancel", "取消"), role: .cancel) {}
        } message: {
            Text(L.text(
                "When Full Automatic is on, every proposal card (the set-up, report interpretation, opening files and saving deliverables) is carried out immediately without waiting for clicks.",
                "开启全自动后，助手提出的建模设置、报告解读、打开结果与保存文件等卡片会立即执行，无需逐项确认。"))
        }
    }

    private func openFind() {
        showFindBar = true
        findHitIndex = 0
        findFocused = true
    }

    private func closeFind() {
        showFindBar = false
        findQuery = ""
        findHitIndex = 0
        findFocused = false
        focusTrigger &+= 1
    }

    private func copyToPasteboard(_ string: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(string, forType: .string)
    }

    private func localizedEffort(_ raw: String) -> String {
        switch raw.lowercased() {
        case "auto": return L.text("auto", "自动")
        case "minimal": return L.text("minimal", "极低")
        case "low": return L.text("low", "低")
        case "medium": return L.text("medium", "中")
        case "high": return L.text("high", "高")
        case "xhigh": return L.text("xhigh", "极高")
        case "max": return L.text("max", "最高")
        default: return raw
        }
    }

    // MARK: - Header

    private var header: some View {
        let provider = chat.provider
        let isServer = provider?.isServer == true
        let cliModels = provider?.models ?? []
        let provID = provider?.id ?? ""
        let forwarded = provider?.isForwarded == true
        let hasKey = chat.hasSavedKey(for: provID) || !chat.apiKey.isEmpty
        let missingKey = isServer && provider?.keyNeeded == true && !hasKey && !forwarded
        let hasModels = isServer ? !chat.modelChoices.isEmpty : !cliModels.isEmpty

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 5) {
                Image(systemName: "sparkles")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(Theme.accent)
                    .accessibilityHidden(true)

                Picker(L.text("Agent", "智能体"), selection: Binding(
                    get: { chat.provider?.id ?? "" },
                    set: { id in
                        chat.select(chat.providers.first(where: { $0.id == id }), app: app)
                        chat.persistCurrentSelection(app)
                    })) {
                    ForEach(chat.providers) { p in
                        Text(p.kind == "api" ? "\(p.label) (API)" : p.label).tag(p.id)
                    }
                }
                .labelsHidden()
                .controlSize(.small)
                .disabled(chat.sending || chat.providers.isEmpty)
                .help(provider?.label ?? L.text("Select AI agent", "选择 AI 智能体"))

                if chat.readingProviders && chat.providers.isEmpty {
                    ProgressView().controlSize(.mini)
                }

                if !isServer {
                    headerIconButton(
                        symbol: "arrow.clockwise",
                        help: L.text("Refresh agent models", "刷新此智能体提供的模型")
                    ) { Task { await chat.loadProviders(app, fresh: true) } }
                } else {
                    Button { showConnection.toggle() } label: {
                        Image(systemName: hasKey || forwarded ? "key.fill" : "key")
                            .font(.system(size: 11.5))
                            .foregroundStyle(missingKey ? Theme.warning
                                             : (hasKey || forwarded ? Theme.good : Theme.mutedText))
                            .frame(width: 22, height: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .helpAndLabel(L.text("API key, address & custom model…",
                                         "API 密钥、地址与手动模型…"))
                    .popover(isPresented: $showConnection, arrowEdge: .bottom) {
                        AssistantConnectionPopover(chat: chat)
                    }

                    Button { showCatalogue.toggle() } label: {
                        HStack(spacing: 3) {
                            Circle().fill(catalogueDot).frame(width: 6, height: 6)
                            Image(systemName: "list.bullet.rectangle")
                                .font(.system(size: 11.5))
                                .foregroundStyle(Theme.mutedText)
                        }
                        .frame(height: 22)
                        .padding(.horizontal, 2)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .helpAndLabel(L.text("Models from this server or cluster…",
                                         "此服务器或集群提供的模型…"))
                    .popover(isPresented: $showCatalogue, arrowEdge: .bottom) {
                        AssistantCatalogueView(chat: chat)
                    }
                }

                Divider().frame(height: 14)

                HStack(spacing: 1) {
                    headerIconButton(
                        symbol: "magnifyingglass",
                        help: L.text("Find in conversation", "在对话中查找")
                    ) { showFindBar ? closeFind() : openFind() }

                    Button { showHistory.toggle() } label: {
                        Image(systemName: "clock.arrow.circlepath")
                            .font(.system(size: 12.5))
                            .foregroundStyle(Theme.mutedText)
                            .frame(width: 22, height: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .helpAndLabel(L.text("Conversation history", "历史对话记录"))
                    .popover(isPresented: $showHistory, arrowEdge: .bottom) {
                        AssistantHistoryPopover(chat: chat) {
                            showHistory = false
                            focusTrigger &+= 1
                        }
                    }

                    Menu {
                        Button(L.text("Copy conversation", "复制整段对话")) {
                            copyToPasteboard(chat.transcriptPlainText())
                        }
                        .disabled(chat.messages.isEmpty)
                        Button(L.text("Export as Markdown…", "导出为 Markdown…")) {
                            chat.exportMarkdown(app)
                        }
                        .disabled(chat.messages.isEmpty)
                        Button(L.text("Export with figures (.zip)…", "连同图像打包导出 (.zip)…")) {
                            chat.exportBundle(app)
                        }
                        .disabled(chat.messages.isEmpty)
                        Divider()
                        Button(L.text("Larger text", "放大字号")) { chat.zoomBy(1, app) }
                        Button(L.text("Smaller text", "缩小字号")) { chat.zoomBy(-1, app) }
                        Button(L.text("Actual size", "实际大小")) { chat.zoomBy(0, app) }
                            .disabled(chat.textZoom == 0)
                        Divider()
                        Button(L.text("Auto save folder…", "全自动保存文件夹…")) {
                            _ = chooseAutoSaveFolder()
                        }
                        if !chat.saveFolder.isEmpty {
                            Button(L.text("Reset Auto save folder", "重置全自动保存路径")) {
                                chat.updateSaveFolder("", app)
                            }
                        }
                        Button(L.text("Custom servers…", "自定义服务器…")) {
                            showServerSheet = true
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                            .font(.system(size: 13))
                            .foregroundStyle(Theme.mutedText)
                            .frame(width: 22, height: 22)
                            .contentShape(Rectangle())
                    }
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .tint(Theme.mutedText)
                    .fixedSize()
                    .helpAndLabel(L.text("Conversation, text size & custom servers",
                                         "复制对话、字号缩放与自定义服务器"))

                    headerIconButton(
                        symbol: "square.and.pencil",
                        help: L.text("New chat", "新对话")
                    ) {
                        confirmNewChat()
                    }
                }
            }

            if hasModels || (isServer && chat.readingModels) || isServer
                || !chat.pickerEfforts.isEmpty {
                HStack(spacing: 6) {
                    if hasModels {
                        Picker(L.text("Model", "模型"), selection: Binding(
                            get: { chat.model },
                            set: {
                                guard $0 != chat.model else { return }
                                chat.model = $0
                                chat.onModelChange(app: app)
                                chat.persistCurrentSelection(app)
                            })) {
                            if isServer {
                                ForEach(chat.modelChoices, id: \.name) {
                                    Text($0.label).tag($0.name)
                                }
                            } else {
                                ForEach(cliModels, id: \.name) { Text($0.name).tag($0.name) }
                            }
                        }
                        .controlSize(.small)
                        .disabled(chat.sending)
                        .help(chat.model)
                    } else if isServer && chat.readingModels {
                        HStack(spacing: 6) {
                            ProgressView().controlSize(.mini)
                            Text(L.text("Loading models…", "正在读取模型列表…"))
                                .font(.caption).foregroundStyle(Theme.mutedText)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    } else if isServer {
                        Button { showConnection = true } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "pencil")
                                Text(L.text("Enter model ID…", "手动输入模型名称…"))
                            }
                            .font(.caption)
                            .foregroundStyle(Theme.accent)
                        }
                        .buttonStyle(.borderless)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if isServer && hasModels && chat.readingModels {
                        ProgressView().controlSize(.mini)
                    }
                    if !chat.pickerEfforts.isEmpty {
                        Picker(L.text("Effort", "强度"), selection: Binding(
                            get: { chat.effort },
                            set: {
                                guard $0 != chat.effort else { return }
                                chat.effort = $0
                                if chat.provider?.isCLI == true {
                                    chat.resetSession(
                                        dividerLabel: chat.messages.isEmpty ? nil : L.text(
                                            "Reasoning effort changed to \($0)",
                                            "推理强度已调整为 \(localizedEffort($0))"))
                                }
                                chat.persistCurrentSelection(app)
                            })) {
                            ForEach(chat.pickerEfforts, id: \.self) {
                                Text(localizedEffort($0)).tag($0)
                            }
                        }
                        .controlSize(.small)
                        .disabled(chat.sending)
                        .frame(width: 78)
                        .help(L.text("Reasoning effort (auto leaves server default)",
                                     "推理强度（自动即使用服务器默认）"))
                    }
                }
                .labelsHidden()
            }

            HStack(spacing: 5) {
                modePill(
                    title: L.text("Auto", "全自动"),
                    symbol: "bolt.fill",
                    isOn: chat.auto,
                    help: L.text("Full automatic: proposed cards execute immediately.",
                                 "全自动：提议卡片立即执行。")
                ) {
                    if chat.auto {
                        chat.auto = false
                        chat.setMode(app)
                        chat.saveSettings(app, ["auto": .bool(false)])
                        chat.appendSystemNote(L.text(
                            "Full automatic turned off — proposals wait for your click.",
                            "已关闭全自动模式——后续提议将等待你确认后执行。"))
                    } else {
                        showAutoAlert = true
                    }
                }
                modePill(
                    title: L.text("Arbiter", "仲裁"),
                    symbol: "scalemass",
                    isOn: chat.arbiter,
                    help: L.text("The arbiter: resolves an open decision against the session's measured checks rather than the model's preference.",
                                 "仲裁：遇到未决问题时按会话中实测的检查结果决定，而非依据模型的偏好。")
                ) {
                    chat.arbiter.toggle()
                    chat.setMode(app)
                }
                Spacer(minLength: 4)
                contextChip
            }

            if missingKey {
                Button { showConnection = true } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "key.fill")
                        Text(L.text("API key required — click to configure",
                                    "需要配置 API 密钥——点击设置"))
                        Spacer(minLength: 0)
                        Image(systemName: "chevron.right")
                    }
                    .font(.caption2)
                    .foregroundStyle(Theme.warning)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(Theme.warning.opacity(0.10),
                                in: RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)
            }

            if isServer,
               let c = chat.catalogue, c.ok == false, let e = c.error, !e.isEmpty {
                Text(e).font(.caption2).foregroundStyle(Theme.warning)
                    .lineLimit(2).truncationMode(.middle)
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 8)
        .background(Theme.card)
    }

    private func headerIconButton(symbol: String, help: String,
                                  action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 12.5))
                .foregroundStyle(Theme.mutedText)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .helpAndLabel(help)
    }

    private func modePill(title: String, symbol: String, isOn: Bool,
                          help: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: symbol)
                    .font(.system(size: 9.5, weight: .semibold))
                Text(title)
                    .font(.system(size: 11, weight: isOn ? .semibold : .medium))
                    .lineLimit(1)
            }
            .fixedSize()
            .foregroundStyle(isOn ? Theme.accent : Theme.mutedText)
            .padding(.horizontal, 7).padding(.vertical, 3)
            .background(
                isOn ? Theme.accent.opacity(0.14) : Theme.inset,
                in: RoundedRectangle(cornerRadius: 6, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(isOn ? Theme.accent.opacity(0.45) : Theme.hairline,
                                  lineWidth: 0.75)
            )
        }
        .buttonStyle(.plain)
        .help(help)
        .accessibilityAddTraits(isOn ? [.isSelected] : [])
        .accessibilityValue(isOn ? L.text("On", "开启") : L.text("Off", "关闭"))
    }

    private var contextChip: some View {
        Button { showContextInspector.toggle() } label: {
            HStack(spacing: 4) {
                Image(systemName: "paperclip")
                    .font(.system(size: 9.5)).foregroundStyle(Theme.accent)
                Text(chat.contextLabel(app))
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.mutedText)
                    .lineLimit(1).truncationMode(.middle)
            }
            .padding(.horizontal, 7).padding(.vertical, 3)
            .background(Theme.inset,
                        in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(L.text("Inspect attached context & privacy", "查看当前上下文与隐私边界"))
        .popover(isPresented: $showContextInspector, arrowEdge: .bottom) {
            AssistantContextPopover(chat: chat)
        }
    }

    private var catalogueDot: Color {
        if chat.readingModels { return Theme.mutedText }
        guard let c = chat.catalogue else { return Theme.mutedText }
        return c.ok == true ? Theme.good : Theme.warning
    }

    // MARK: - Transcript

    @ViewBuilder
    private var transcript: some View {
        let hits = findMatchIDs
        let activeHitID: UUID? = (showFindBar && !hits.isEmpty)
            ? hits[min(max(0, findHitIndex), hits.count - 1)] : nil
        ScrollViewReader { proxy in
            ZStack(alignment: .bottomTrailing) {
                VStack(spacing: 0) {
                    if showFindBar {
                        findBar(proxy: proxy, hits: hits)
                        Divider()
                    }
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            if chat.messages.isEmpty { welcome }
                            let lastAssistantID = chat.messages.last(where: { $0.role == .assistant })?.id
                            ForEach(chat.messages) { m in
                                AssistantMessageRow(
                                    message: m,
                                    isStreaming: chat.sending && m.id == chat.messages.last?.id,
                                    isLastAssistant: m.id == lastAssistantID,
                                    isActiveHit: activeHitID == m.id,
                                    highlightQuery: activeFindQuery,
                                    zoom: chat.textZoom,
                                    onFind: openFind,
                                    onCopy: copyToPasteboard,
                                    onRegenerate: {
                                        chat.regenerateLastReply(app)
                                    },
                                    onEditUser: {
                                        chat.editAndResend(messageID: m.id)
                                        focusTrigger &+= 1
                                    }
                                )
                                .id(m.id)
                            }
                            if let e = chat.error {
                                HStack(alignment: .top, spacing: 8) {
                                    AssistantErrorBanner(message: e)
                                    Button {
                                        chat.error = nil
                                    } label: {
                                        Image(systemName: "xmark")
                                            .font(.caption)
                                            .foregroundStyle(Theme.mutedText)
                                    }
                                    .buttonStyle(.borderless)
                                    .padding(.top, 8)
                                    .helpAndLabel(L.text("Dismiss error", "关闭错误提示"))
                                }
                            }
                            Color.clear.frame(height: 1).id("bottom")
                                .background(
                                    GeometryReader { geo in
                                        Color.clear.preference(
                                            key: BottomOffsetKey.self,
                                            value: geo.frame(in: .named("chatScroll")).maxY)
                                    }
                                )
                        }
                        .padding(.horizontal, 14).padding(.vertical, 12)
                    }
                    .coordinateSpace(name: "chatScroll")
                    .background(
                        GeometryReader { geo in
                            Color.clear
                                .onAppear {
                                    scrollTracker.viewportHeight = geo.size.height
                                    updateStickToBottom()
                                    if !chat.messages.isEmpty {
                                        proxy.scrollTo("bottom", anchor: .bottom)
                                    }
                                }
                                .onChange(of: geo.size.height) { _, h in
                                    scrollTracker.viewportHeight = h
                                    updateStickToBottom()
                                }
                        }
                    )
                    .onPreferenceChange(BottomOffsetKey.self) { maxY in
                        guard maxY.isFinite else { return }
                        if abs(maxY - scrollTracker.bottomMaxY) < 2.0 { return }
                        scrollTracker.bottomMaxY = maxY
                        updateStickToBottom()
                    }
                    .onChange(of: chat.messages.count) { _, _ in
                        if !showFindBar {
                            stickToBottom = true
                            scrollTracker.programmaticScrollUntil = Date().addingTimeInterval(0.25)
                            scrollTracker.lastStreamScrollAt = Date()
                            var tx = Transaction(animation: nil)
                            tx.disablesAnimations = true
                            withTransaction(tx) {
                                proxy.scrollTo("bottom", anchor: .bottom)
                            }
                        }
                    }
                    .onChange(of: chat.transcriptRevision) { _, _ in
                        if stickToBottom && !showFindBar {
                            let now = Date()
                            // Coalesce streaming scroll updates (~12 Hz) without animation to
                            // eliminate layout-preference feedback jitter during SSE streaming.
                            if !chat.sending
                                || now.timeIntervalSince(scrollTracker.lastStreamScrollAt) >= 0.08 {
                                scrollTracker.lastStreamScrollAt = now
                                scrollTracker.programmaticScrollUntil = now.addingTimeInterval(0.22)
                                var tx = Transaction(animation: nil)
                                tx.disablesAnimations = true
                                withTransaction(tx) {
                                    proxy.scrollTo("bottom", anchor: .bottom)
                                }
                            }
                        }
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                if !stickToBottom && !chat.messages.isEmpty {
                    Button {
                        stickToBottom = true
                        withAnimation(.easeOut(duration: 0.18)) {
                            proxy.scrollTo("bottom", anchor: .bottom)
                        }
                    } label: {
                        Image(systemName: "arrow.down")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(Theme.text)
                            .frame(width: 28, height: 28)
                            .background(Theme.card, in: Circle())
                            .overlay(Circle().stroke(Theme.hairline, lineWidth: 1))
                            .shadow(color: .black.opacity(0.12), radius: 3, y: 1)
                    }
                    .buttonStyle(.plain)
                    .padding(12)
                    .helpAndLabel(L.text("Scroll to latest", "回到底部最新消息"))
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func updateStickToBottom() {
        let vh = scrollTracker.viewportHeight
        guard !chat.messages.isEmpty, vh > 1 else {
            if !stickToBottom { stickToBottom = true }
            return
        }
        let maxY = scrollTracker.bottomMaxY
        if maxY <= vh + 44 {
            if !stickToBottom { stickToBottom = true }
        } else if maxY > vh + 110 && Date() >= scrollTracker.programmaticScrollUntil {
            if stickToBottom { stickToBottom = false }
        }
    }

    private func findBar(proxy: ScrollViewProxy, hits: [UUID]) -> some View {
        let clamped = hits.isEmpty ? 0 : min(max(0, findHitIndex), hits.count - 1)
        return HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.caption).foregroundStyle(Theme.mutedText)
            TextField(L.text("Find in conversation…", "在对话中查找…"), text: $findQuery)
                .textFieldStyle(.plain)
                .font(.callout)
                .focused($findFocused)
                .onChange(of: findQuery) { _, _ in
                    findHitIndex = 0
                    if let first = findMatchIDs.first {
                        withAnimation { proxy.scrollTo(first, anchor: .center) }
                    }
                }
                .onSubmit { stepFind(by: 1, proxy: proxy) }
                .onExitCommand { closeFind() }
            Text(hits.isEmpty ? "0/0" : "\(clamped + 1)/\(hits.count)")
                .font(.caption.monospacedDigit())
                .foregroundStyle(Theme.mutedText)
            Button { stepFind(by: -1, proxy: proxy) } label: {
                Image(systemName: "chevron.up")
            }
            .buttonStyle(.borderless)
            .disabled(hits.isEmpty)
            .helpAndLabel(L.text("Previous match", "上一条匹配"))
            Button { stepFind(by: 1, proxy: proxy) } label: {
                Image(systemName: "chevron.down")
            }
            .buttonStyle(.borderless)
            .disabled(hits.isEmpty)
            .helpAndLabel(L.text("Next match", "下一条匹配"))
            Button { closeFind() } label: {
                Image(systemName: "xmark")
            }
            .buttonStyle(.borderless)
            .helpAndLabel(L.text("Close find bar", "关闭查找栏"))
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
        .background(Theme.card)
    }

    private func stepFind(by delta: Int, proxy: ScrollViewProxy) {
        let hits = findMatchIDs
        guard !hits.isEmpty else { return }
        findHitIndex = (findHitIndex + delta + hits.count) % hits.count
        withAnimation { proxy.scrollTo(hits[findHitIndex], anchor: .center) }
    }

    private var welcome: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                AssistantIconTile(symbol: "sparkles", size: 32)
                VStack(alignment: .leading, spacing: 2) {
                    Text(L.text("Ask about your analysis", "咨询分析问题"))
                        .font(.system(size: 14, weight: .semibold))
                    Text(L.text("Reads the active table, fits and results through normet's tools.",
                                "直接通过 normet 工具读取当前数据、拟合与结果。"))
                        .font(.caption)
                        .foregroundStyle(Theme.mutedText)
                }
            }
            .padding(.bottom, 2)

            VStack(spacing: 8) {
                ForEach(chat.welcomePrompts(app), id: \.self) { q in
                    prompt(q)
                }
            }
        }
        .padding(.top, 6)
    }

    private func prompt(_ question: String) -> some View {
        Button {
            chat.draft = question
            focusTrigger &+= 1
        } label: {
            HStack(alignment: .center, spacing: 8) {
                Text(question)
                    .font(AssistantTypography.bodyFont(size: max(11, baseFontSize - 0.5)))
                    .multilineTextAlignment(.leading)
                Spacer(minLength: 4)
                Image(systemName: "text.insert")
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.mutedText)
            }
            .padding(.horizontal, 11).padding(.vertical, 9)
            .assistantCard(radius: 10)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(L.text("Insert into message box", "填入输入框"))
    }

    // MARK: - Actions

    @discardableResult
    private func chooseAutoSaveFolder() -> Bool {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = L.text("Use this folder", "使用此文件夹")
        if !chat.saveFolder.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: chat.saveFolder)
        }
        if panel.runModal() == .OK, let url = panel.url {
            chat.updateSaveFolder(url.path, app)
            return true
        }
        return false
    }

    private func confirmNewChat() {
        if chat.sending {
            let alert = NSAlert()
            alert.messageText = L.text("Start a new conversation?", "确定开启新对话？")
            alert.informativeText = L.text(
                "The assistant is still answering. Starting a new chat will stop the current turn and clear this transcript.",
                "助手仍在回答当前问题。开启新对话会停止本次回答并清空当前记录。")
            alert.addButton(withTitle: L.text("New chat", "开启新对话"))
            alert.addButton(withTitle: L.text("Cancel", "取消"))
            guard alert.runModal() == .alertFirstButtonReturn else { return }
        }
        chat.newChat(app)
        focusTrigger &+= 1
    }

    private func attemptSend() {
        let raw = chat.draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !chat.sending, app.isConnected,
              chat.provider != nil,
              !(chat.provider?.kind == "api"
                && chat.model.trimmingCharacters(in: .whitespaces).isEmpty)
        else { return }
        let (localAction, expanded) = AssistantSlashCommand.expand(raw, lang: app.language)
        if localAction == "export" {
            chat.draft = ""
            chat.exportMarkdown(app)
            return
        }
        if localAction == "new" {
            chat.draft = ""
            confirmNewChat()
            return
        }
        guard !expanded.isEmpty || !chat.pendingAttachments.isEmpty else { return }
        if chat.needsDataConsent(app) {
            pendingConsentPrompt = expanded
            showConsentAlert = true
            return
        }
        chat.draft = ""
        chat.send(app, expanded, typed: true)
    }
}

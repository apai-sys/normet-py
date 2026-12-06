import AppKit
import SwiftUI

// MARK: - Assistant view

/// The conversational AI assistant: a subscription CLI agent (the analyst's own plan)
/// or an API/local model, driven through the bridge and given the engine's tools.
///
/// The conversation itself lives in `AppModel.assistantChat`, so closing this column
/// and opening it again keeps what was said and the agent's session.
struct AssistantView: View {
    @Bindable var model: AppModel
    @State private var draft = ""
    @State private var composerFocused = false
    @State private var showCatalogue = false
    @State private var showConnection = false
    @State private var showServerSheet = false
    @State private var focusTrigger = 0
    @State private var stickToBottom = true
    @State private var scrollTracker = AssistantTranscriptScrollTracker()
    @State private var showFindBar = false
    @State private var findQuery = ""
    @State private var findHitIndex = 0
    @FocusState private var findFocused: Bool

    private var L: Language { model.language }
    private var chat: ChatModel { model.assistantChat }

    private var baseFontSize: CGFloat {
        max(9, 13 + CGFloat(chat.textZoom))
    }

    private var findMatchIDs: [UUID] {
        let q = findQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return [] }
        return chat.messages.filter { m in
            m.text.lowercased().contains(q)
                || m.stepItems.contains(where: {
                    $0.callLine.lowercased().contains(q) || $0.output.lowercased().contains(q)
                })
                || m.proposals.contains(where: { $0.reasons.lowercased().contains(q) })
        }.map(\.id)
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Rule()
            transcript
            Rule()
            composerArea
        }
        .background(Theme.canvas)
        .foregroundStyle(Theme.text)
        .tint(Theme.accent)
        .background(keyboardShortcuts)
        // The bridge cannot be read before it is running; a snapshot taken without an
        // engine must not paint its failure over a seeded transcript.
        .task(id: model.isConnected) {
            // A seeded demo already carries its agent; reading the bridge would
            // replace it mid-render.
            if model.isConnected && chat.providers.isEmpty {
                await chat.loadProviders(model)
            }
        }
        .task(id: chat.provider?.id) { await chat.loadModels(model) }
        .sheet(isPresented: $showServerSheet) {
            AssistantCustomServerSheet(model: model)
        }
    }

    /// Hidden buttons providing `⌘F`, `⌘+`/`⌘=`, `⌘-`, `⌘0` shortcuts inside the column.
    @ViewBuilder
    private var keyboardShortcuts: some View {
        Group {
            Button("") { openFind() }
                .keyboardShortcut("f", modifiers: .command)
            Button("") { chat.zoomBy(1, model) }
                .keyboardShortcut("=", modifiers: .command)
            Button("") { chat.zoomBy(-1, model) }
                .keyboardShortcut("-", modifiers: .command)
            Button("") { chat.zoomBy(0, model) }
                .keyboardShortcut("0", modifiers: .command)
        }
        .opacity(0)
        .frame(width: 0, height: 0)
        .allowsHitTesting(false)
    }

    private func openFind() {
        showFindBar = true
        findHitIndex = 0
        findFocused = true
    }

    private func closeFind() {
        showFindBar = false
        findFocused = false
        focusTrigger &+= 1
    }

    private func copyToPasteboard(_ string: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(string, forType: .string)
    }

    // MARK: Header (four rows)

    private var header: some View {
        let provider = chat.provider
        let isServer = provider?.isServer == true
        let cliModels = provider?.models ?? []
        let provID = provider?.id ?? ""
        let forwarded = provider?.isForwarded == true
        let hasKey = chat.hasSavedKey(for: provID) || !chat.apiKey.isEmpty
        let missingKey = isServer && provider?.keyNeeded == true && !hasKey && !forwarded
        return VStack(alignment: .leading, spacing: 7) {
            // Row 1: compact title + uniform muted icon bar
            HStack(spacing: 7) {
                IconTile(symbol: "bubble.left.and.text.bubble.right", size: 26)
                Text(L.text("AI assistant", "AI 助手"))
                    .font(.system(size: 13.5, weight: .semibold))
                Spacer(minLength: 4)
                HStack(spacing: 2) {
                    headerIconButton(
                        symbol: "magnifyingglass",
                        help: L.text("Find in conversation (⌘F)", "在对话中查找 (⌘F)")
                    ) { openFind() }

                    Menu {
                        Button(L.text("Copy conversation", "复制整段对话")) {
                            copyToPasteboard(chat.transcriptPlainText())
                        }
                        .disabled(chat.messages.isEmpty)
                        Divider()
                        Button(L.text("Larger text (⌘+)", "放大字号 (⌘+)")) {
                            chat.zoomBy(1, model)
                        }
                        Button(L.text("Smaller text (⌘-)", "缩小字号 (⌘-)")) {
                            chat.zoomBy(-1, model)
                        }
                        Button(L.text("Actual size (⌘0)", "实际大小 (⌘0)")) {
                            chat.zoomBy(0, model)
                        }
                        .disabled(chat.textZoom == 0)
                        Divider()
                        Button(L.text("Auto save folder…", "全自动保存文件夹…")) {
                            chooseAutoSaveFolder()
                        }
                        if !chat.saveFolder.isEmpty {
                            Button(L.text("Reset Auto save folder", "重置全自动保存路径")) {
                                chat.updateSaveFolder("", model)
                            }
                        }
                        Button(L.text("Custom servers…", "自定义服务器…")) {
                            showServerSheet = true
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                            .font(.system(size: 13.5))
                            .foregroundStyle(Theme.mutedText)
                            .frame(width: 24, height: 24)
                            .contentShape(Rectangle())
                    }
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .tint(Theme.mutedText)
                    .fixedSize()
                    .help(L.text("Conversation, text size & custom servers",
                                 "复制对话、字号缩放与自定义服务器"))

                    headerIconButton(
                        symbol: "square.and.pencil",
                        help: L.text("New chat", "新对话")
                    ) {
                        chat.newChat()
                        focusTrigger &+= 1
                    }
                }
            }

            // Row 2: provider selector + Key/Address & Catalogue popovers
            HStack(spacing: 6) {
                Picker(L.text("Agent", "智能体"), selection: Binding(
                    get: { chat.provider?.id ?? "" },
                    set: { id in
                        chat.select(chat.providers.first(where: { $0.id == id }))
                        chat.persistCurrentSelection(model)
                    })) {
                    ForEach(chat.providers) { p in
                        Text(providerLabel(p)).tag(p.id)
                    }
                }
                .controlSize(.small)
                .help(provider?.label ?? "")
                if chat.readingProviders && chat.providers.isEmpty {
                    ProgressView().controlSize(.mini)
                }
                if provider?.isCLI == true, !cliModels.isEmpty {
                    headerIconButton(
                        symbol: "arrow.clockwise",
                        help: L.text("Read the models this agent offers now",
                                     "读取此智能体当前提供的模型")
                    ) { Task { await chat.loadProviders(model, fresh: true) } }
                }
                if isServer {
                    Button { showConnection.toggle() } label: {
                        Image(systemName: hasKey || forwarded ? "key.fill" : "key")
                            .font(.system(size: 12))
                            .foregroundStyle(missingKey ? Theme.warning
                                             : (hasKey || forwarded ? Theme.good : Theme.mutedText))
                            .frame(width: 22, height: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .helpAndLabel(L.text("API key & server address…", "API 密钥与服务器地址…"))
                    .popover(isPresented: $showConnection, arrowEdge: .bottom) {
                        AssistantConnectionPopover(model: model)
                    }

                    Button { showCatalogue.toggle() } label: {
                        HStack(spacing: 4) {
                            Circle().fill(catalogueDot).frame(width: 6.5, height: 6.5)
                            Image(systemName: "list.bullet.rectangle")
                                .font(.system(size: 12))
                                .foregroundStyle(Theme.mutedText)
                        }
                        .frame(height: 22)
                        .padding(.horizontal, 2)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .helpAndLabel(L.text("Models from this server…",
                                          "此服务器提供的模型…"))
                    .popover(isPresented: $showCatalogue, arrowEdge: .bottom) {
                        AssistantCatalogueView(model: model)
                    }
                }
            }
            .labelsHidden()

            // Row 3: model + compact effort picker
            let hasModels = !chat.modelChoices.isEmpty
            if hasModels || !chat.pickerEfforts.isEmpty {
                HStack(spacing: 6) {
                    if hasModels {
                        Picker(L.text("Model", "模型"), selection: Binding(
                            get: { chat.model },
                            set: {
                                guard $0 != chat.model else { return }
                                chat.model = $0
                                chat.onModelChange()
                                chat.persistCurrentSelection(model)
                            })) {
                            ForEach(chat.modelChoices, id: \.name) {
                                Text($0.label).tag($0.name)
                            }
                        }
                        .controlSize(.small)
                        .help(chat.model)
                        if isServer, chat.readingModels { ProgressView().controlSize(.mini) }
                    }
                    if !chat.pickerEfforts.isEmpty {
                        Picker(L.text("Effort", "强度"), selection: Binding(
                            get: { chat.effort },
                            set: {
                                guard $0 != chat.effort else { return }
                                chat.effort = $0
                                chat.resetSession()
                                chat.persistCurrentSelection(model)
                            })) {
                            ForEach(chat.pickerEfforts, id: \.self) { Text($0).tag($0) }
                        }
                        .controlSize(.small)
                        .frame(width: 82)
                        .help(L.text("Reasoning effort (auto leaves the provider default)",
                                     "推理强度（auto 使用服务商默认）"))
                    }
                }
                .labelsHidden()
            }

            // Row 4: compact mode pills + attached workspace chip
            HStack(spacing: 6) {
                modePill(
                    title: L.text("Auto", "全自动"),
                    symbol: "bolt.fill",
                    isOn: Binding(get: { chat.auto }, set: { chat.auto = $0; chat.setMode(model) }),
                    help: L.text("Full automatic: a recommended set-up is applied and trained at once, saves write to the chosen folder, and the chain walks the stages the data can reach.",
                                 "全自动：推荐的建模设置立即应用并训练，保存自动写入所选文件夹，流程按数据可到达的阶段依次推进。")
                )
                modePill(
                    title: L.text("Arbiter", "仲裁"),
                    symbol: "scalemass",
                    isOn: Binding(get: { chat.arbiter }, set: { chat.arbiter = $0; chat.setMode(model) }),
                    help: L.text("The set-up's arbiter: where the context carries a factor scan's bend, a proposal that misses it says so on its card. Normet has no scan of its own, so the card never invents one.",
                                 "建模设置仲裁：上下文带有因子扫描拐点时，与之不符的提议会在卡片上注明。Normet 自身不做扫描，卡片不会虚构拐点。")
                )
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
                    .padding(.horizontal, 8).padding(.vertical, 5)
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
        .padding(.horizontal, 12).padding(.vertical, 10)
        .background(Theme.card)
    }

    private func providerLabel(_ p: AssistantProvider) -> String {
        if p.isServer {
            return "\(p.label) \(L.text("(API)", "（API）"))"
        }
        if !p.installed {
            return p.label + L.text(" — not installed", " — 未安装")
        }
        return p.label
    }

    private func headerIconButton(symbol: String, help: String,
                                  action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 13))
                .foregroundStyle(Theme.mutedText)
                .frame(width: 24, height: 24)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .helpAndLabel(help)
    }

    private func modePill(title: String, symbol: String, isOn: Binding<Bool>,
                          help: String) -> some View {
        Button { isOn.wrappedValue.toggle() } label: {
            HStack(spacing: 4) {
                Image(systemName: symbol)
                    .font(.system(size: 9.5, weight: .semibold))
                Text(title)
                    .font(.system(size: 11, weight: isOn.wrappedValue ? .semibold : .medium))
            }
            .foregroundStyle(isOn.wrappedValue ? Theme.accent : Theme.mutedText)
            .padding(.horizontal, 7).padding(.vertical, 3.5)
            .background(
                isOn.wrappedValue ? Theme.accent.opacity(0.14) : Theme.inset,
                in: RoundedRectangle(cornerRadius: 6, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(isOn.wrappedValue ? Theme.accent.opacity(0.45) : Theme.hairline,
                                  lineWidth: 0.75)
            )
        }
        .buttonStyle(.plain)
        .help(help)
    }

    private var contextChip: some View {
        HStack(spacing: 4) {
            Image(systemName: "paperclip")
                .font(.system(size: 9.5)).foregroundStyle(Theme.accent)
            Text(chat.contextLabel(model))
                .font(.system(size: 11))
                .foregroundStyle(Theme.mutedText)
                .lineLimit(1).truncationMode(.middle)
        }
        .padding(.horizontal, 7).padding(.vertical, 3.5)
        .background(Theme.inset,
                    in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        .help(chat.contextLabel(model))
    }

    private var catalogueDot: Color {
        if chat.readingModels { return Theme.mutedText }
        guard let c = chat.catalogue else { return Theme.mutedText }
        return c.ok == true ? Theme.good : Theme.warning
    }

    // MARK: Transcript, Find Bar & Jump-to-Bottom

    @ViewBuilder
    private var transcript: some View {
        ScrollViewReader { proxy in
            ZStack(alignment: .bottomTrailing) {
                VStack(spacing: 0) {
                    if showFindBar {
                        findBar(proxy: proxy)
                        Rule()
                    }
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 14) {
                            if chat.messages.isEmpty { welcome }
                            ForEach(chat.messages) { m in
                                bubble(m)
                                    .id(m.id)
                            }
                            if let e = chat.error { AssistantErrorBanner(message: e) }
                            Color.clear.frame(height: 1).id("bottom")
                                .background(
                                    GeometryReader { geo in
                                        Color.clear.preference(
                                            key: AssistantBottomOffsetKey.self,
                                            value: geo.frame(in: .named("chatScroll")).maxY)
                                    }
                                )
                        }
                        .padding(.horizontal, 14).padding(.vertical, 14)
                    }
                    .coordinateSpace(name: "chatScroll")
                    .background(
                        GeometryReader { geo in
                            Color.clear
                                .onAppear {
                                    scrollTracker.viewportHeight = geo.size.height
                                    updateStickToBottom()
                                }
                                .onChange(of: geo.size.height) { _, h in
                                    scrollTracker.viewportHeight = h
                                    updateStickToBottom()
                                }
                        }
                    )
                    .onPreferenceChange(AssistantBottomOffsetKey.self) { maxY in
                        scrollTracker.bottomMaxY = maxY
                        updateStickToBottom()
                    }
                    .onChange(of: chat.messages.count) { _, _ in
                        stickToBottom = true
                        withAnimation(.easeOut(duration: 0.15)) {
                            proxy.scrollTo("bottom", anchor: .bottom)
                        }
                    }
                    .onChange(of: chat.messages.last?.text) { _, _ in
                        if stickToBottom && !showFindBar {
                            proxy.scrollTo("bottom", anchor: .bottom)
                        }
                    }
                    .onChange(of: chat.messages.last?.stepItems.count) { _, _ in
                        if stickToBottom && !showFindBar {
                            proxy.scrollTo("bottom", anchor: .bottom)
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
                    .help(L.text("Scroll to latest", "回到底部最新消息"))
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
        } else if maxY > vh + 110 {
            if stickToBottom { stickToBottom = false }
        }
    }

    private func findBar(proxy: ScrollViewProxy) -> some View {
        let hits = findMatchIDs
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
            Button { stepFind(by: 1, proxy: proxy) } label: {
                Image(systemName: "chevron.down")
            }
            .buttonStyle(.borderless)
            .disabled(hits.isEmpty)
            Button { closeFind() } label: {
                Image(systemName: "xmark")
            }
            .buttonStyle(.borderless)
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
                IconTile(symbol: "sparkles", size: 32)
                VStack(alignment: .leading, spacing: 2) {
                    Text(L.text("Ask about your analysis", "咨询分析问题"))
                        .font(.system(size: 14, weight: .semibold))
                    Text(L.text("Reads the table, the trained model and the results on screen through normet's tools.",
                                "通过 normet 工具读取表格、已训练模型与屏幕上的结果。"))
                        .font(.caption)
                        .foregroundStyle(Theme.mutedText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.bottom, 2)

            VStack(spacing: 8) {
                if model.table == nil {
                    prompt(L.text("What data do I need to train a model?",
                                  "训练模型需要哪些数据？"))
                    prompt(L.text("Summarize what the current workspace holds.",
                                  "总结当前工作区已有哪些内容。"))
                } else {
                    prompt(L.text("Inspect the table and propose a target and predictors.",
                                  "查看表格并推荐目标与预测变量。"))
                    prompt(L.text("Which meteorological covariates should I use?",
                                  "应该选哪些气象协变量？"))
                    prompt(L.text("Read the fit and say what would improve it.",
                                  "解读拟合结果并说明如何改进。"))
                }
            }
        }
        .padding(.top, 6)
    }

    private func prompt(_ question: String) -> some View {
        Button {
            draft = question
            focusTrigger &+= 1
        } label: {
            HStack(alignment: .center, spacing: 8) {
                Text(question)
                    .font(AssistantTypography.bodyFont(size: max(11, baseFontSize - 0.5)))
                    .multilineTextAlignment(.leading)
                Spacer(minLength: 4)
                Image(systemName: "arrow.up.right")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(Theme.mutedText)
            }
            .padding(.horizontal, 11).padding(.vertical, 9)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Theme.hairline, lineWidth: 1)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    // MARK: Bubbles, Expandable Tool Steps & Action Cards

    @ViewBuilder
    private func bubble(_ m: ChatMessage) -> some View {
        let hits = findMatchIDs
        let isActiveHit = showFindBar && !hits.isEmpty
            && hits[min(max(0, findHitIndex), hits.count - 1)] == m.id
        VStack(alignment: m.role == .user ? .trailing : .leading, spacing: 7) {
            if !m.stepItems.isEmpty {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(m.stepItems) { step in
                        AssistantStepRow(step: step, zoom: chat.textZoom)
                    }
                }
            }
            let isStreaming = chat.sending && m.id == chat.messages.last?.id
            let hasCards = !m.proposals.isEmpty || !m.openings.isEmpty
                || !m.saves.isEmpty || !m.fits.isEmpty
            if m.role == .user || !m.text.isEmpty || isStreaming || !hasCards || m.interrupted {
                if m.role == .user {
                    HStack {
                        Spacer(minLength: 36)
                        Text(m.text)
                            .font(AssistantTypography.bodyFont(size: baseFontSize))
                            .lineSpacing(3)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.horizontal, 12).padding(.vertical, 8)
                            .background(Theme.accentWash,
                                        in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(isActiveHit ? Theme.accent
                                                  : Theme.accent.opacity(0.28),
                                                  lineWidth: isActiveHit ? 1.5 : 1)
                            )
                            .contextMenu { bubbleMenu(m) }
                    }
                } else {
                    Group {
                        if !m.text.isEmpty {
                            MarkdownText(text: m.text, zoom: chat.textZoom)
                                .foregroundStyle(m.failed ? Theme.critical : Theme.text)
                        } else if isStreaming {
                            Text("…")
                                .font(.system(size: baseFontSize))
                                .foregroundStyle(Theme.mutedText)
                        } else if m.interrupted {
                            Text(L.text("(stopped — session changed)",
                                        "（已停止——会话已切换）"))
                                .font(.system(size: baseFontSize - 1))
                                .foregroundStyle(Theme.mutedText)
                        } else {
                            Text(L.text("(no reply)", "（无回复）"))
                                .font(.system(size: baseFontSize - 1))
                                .foregroundStyle(Theme.mutedText)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, m.failed ? 10 : 2)
                    .padding(.vertical, m.failed ? 8 : 1)
                    .background(
                        m.failed ? Theme.critical.opacity(0.09) : Color.clear,
                        in: RoundedRectangle(cornerRadius: 8, style: .continuous)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(isActiveHit ? Theme.accent
                                    : (m.failed ? Theme.critical.opacity(0.32) : Color.clear),
                                    lineWidth: isActiveHit ? 1.5 : 1)
                    )
                    .contextMenu { bubbleMenu(m) }
                }
            }
            if !m.notes.isEmpty {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(Array(m.notes.enumerated()), id: \.offset) { _, note in
                        HStack(alignment: .firstTextBaseline, spacing: 5) {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .font(.system(size: 9.5))
                                .foregroundStyle(Theme.mutedText)
                            Text(note)
                                .font(AssistantTypography.bodyFont(size: max(9.5, baseFontSize - 1.5)))
                                .foregroundStyle(Theme.mutedText)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(.horizontal, 4)
                    }
                }
            }
            ForEach(Array(m.proposals.enumerated()), id: \.offset) { idx, p in
                proposalCard(p, messageID: m.id, index: idx)
            }
            ForEach(Array(m.openings.enumerated()), id: \.offset) { idx, o in
                openingCard(o, messageID: m.id, index: idx)
            }
            ForEach(Array(m.saves.enumerated()), id: \.offset) { idx, s in
                AssistantSaveCard(model: model, messageID: m.id, index: idx, save: s)
            }
            ForEach(Array(m.fits.enumerated()), id: \.offset) { _, fit in
                fitRow(fit)
            }
        }
        .frame(maxWidth: .infinity, alignment: m.role == .user ? .trailing : .leading)
    }

    @ViewBuilder
    private func bubbleMenu(_ m: ChatMessage) -> some View {
        if !m.text.isEmpty {
            Button(L.text("Copy text", "复制正文")) {
                copyToPasteboard(m.text)
            }
        }
        Button(L.text("Copy message", "复制此条消息")) {
            copyToPasteboard(m.transcriptEntry)
        }
        Button(L.text("Copy conversation", "复制整段对话")) {
            copyToPasteboard(chat.transcriptPlainText())
        }
        Divider()
        Button(L.text("Find in conversation…", "在对话中查找…")) {
            openFind()
        }
    }

    private func proposalCard(_ p: AssistantProposal, messageID: UUID, index: Int) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "checkmark.seal.fill")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Recommended setup", "推荐建模设置"))
                    .font(.callout).fontWeight(.semibold)
                Spacer(minLength: 4)
                if !p.confidence.isEmpty {
                    Text(L.text("conf. \(p.confidence)", "置信度 \(p.confidence)"))
                        .font(.caption2).foregroundStyle(Theme.mutedText)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(Theme.inset, in: Capsule())
                }
            }
            VStack(alignment: .leading, spacing: 4) {
                Text(L.text("Target: ", "目标：") + (p.target.isEmpty
                     ? L.text("none", "无") : p.target))
                    .font(.caption).fontWeight(.medium)
                    .textSelection(.enabled)
                HStack(alignment: .firstTextBaseline, spacing: 5) {
                    Text(L.text("Predictors:", "预测变量："))
                        .font(.caption).fixedSize()
                    Flow(spacing: 4) {
                        ForEach(p.predictors, id: \.self) { predictor in
                            Text(predictor)
                                .font(.system(size: 10.5))
                                .padding(.horizontal, 6).padding(.vertical, 2)
                                .background(Theme.inset, in: Capsule())
                                .overlay(Capsule().strokeBorder(Theme.hairline))
                        }
                    }
                }
            }
            if let bend = p.bend, bend != p.factors {
                Label(L.text("The scan's bend reads \(bend) — this set-up misses it.",
                             "扫描拐点读数为 \(bend) — 此设置与其不符。"),
                      systemImage: "exclamationmark.triangle.fill")
                    .font(.caption).foregroundStyle(Theme.warning)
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
                Label(L.text("Applied — training started", "已应用——训练已开始"),
                      systemImage: "checkmark.circle.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else {
                Button(L.text("Apply this set-up and train", "应用此设置并训练")) {
                    chat.applyProposal(messageID: messageID, index: index, model)
                }
                .prominent()
                .controlSize(.small)
                .padding(.top, 2)
            }
            if let s = p.bendSummary, !s.isEmpty, p.bend != nil {
                Text(s).font(.caption2).foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }

    private func openingCard(_ o: AssistantOpening, messageID: UUID, index: Int) -> some View {
        // A file the window has no reader for (a Qt .normet bundle) is shown in
        // Finder, so the card says that rather than promising an Open.
        let opens = ChatModel.openableExtensions.contains(
            (o.path as NSString).pathExtension.lowercased())
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "doc.text.magnifyingglass")
                    .foregroundStyle(Theme.accent)
                Text(opens ? L.text("Open a file", "打开文件")
                           : L.text("Show a file", "显示文件"))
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
            if o.carriedOut {
                Label(opens
                        ? L.text("Opened at once (full automatic is on)",
                                 "已立即打开（全自动开启）")
                        : L.text("Shown at once (full automatic is on)",
                                 "已立即在访达中显示（全自动开启）"),
                      systemImage: "bolt.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else if o.applied {
                Label(opens ? L.text("Opened", "已打开")
                            : L.text("Shown in Finder", "已在访达中显示"),
                      systemImage: "checkmark.circle.fill")
                    .font(.caption2).foregroundStyle(Theme.good)
            } else {
                Button(opens ? L.text("Open it", "打开")
                             : L.text("Show in Finder", "在访达中显示")) {
                    chat.applyOpening(messageID: messageID, index: index, path: o.path, model)
                }
                .prominent()
                .controlSize(.small)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }

    private func fitRow(_ fit: AssistantFit) -> some View {
        let active = chat.isActive(fit, model)
        let what = fit.isRunArchive
            ? (active ? L.text("Active run archive: ", "当前运行档案：")
                      : L.text("Run archive (not active): ", "运行档案（非当前）："))
            : (active ? L.text("Active file: ", "当前文件：")
                      : L.text("File (not active): ", "文件（非当前）："))
        let name = (fit.path as NSString).lastPathComponent
        return VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .top, spacing: 6) {
                Label(what + name,
                      systemImage: active ? "checkmark.circle.fill" : "shippingbox")
                    .font(AssistantTypography.bodyFont(size: max(10, baseFontSize - 1.5)))
                    .foregroundStyle(active ? Theme.good : Theme.mutedText)
                    .lineLimit(2).truncationMode(.middle)
                    .help(fit.path)
                Spacer(minLength: 4)
                if !fit.path.isEmpty {
                    Button { revealInFinder(fit.path) } label: {
                        Image(systemName: "magnifyingglass")
                            .font(.system(size: 10.5))
                            .foregroundStyle(Theme.mutedText)
                    }
                    .buttonStyle(.borderless)
                    .helpAndLabel(L.text("Reveal in Finder", "在访达中显示"))
                }
            }
            if !active && !fit.path.isEmpty {
                HStack(spacing: 6) {
                    Button(fit.isRunArchive
                           ? L.text("Make active", "设为当前")
                           : L.text("Open", "打开")) {
                        chat.makeFitActive(fit, model)
                    }
                    .controlSize(.small)
                }
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }

    // MARK: Unified compact composer card

    private var canSend: Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && chat.provider != nil
            && !(chat.provider?.isServer == true && chat.model.isEmpty)
    }

    private var composerArea: some View {
        let suggestion = chat.suggestedPrompt(model)
        return VStack(spacing: 0) {
            VStack(spacing: 4) {
                AssistantComposerInput(
                    text: $draft,
                    placeholder: L.text("Message the assistant…", "给助手发消息…"),
                    suggestion: suggestion,
                    fontSize: baseFontSize,
                    focusTrigger: focusTrigger,
                    onFocusChange: { focused in
                        if composerFocused != focused { composerFocused = focused }
                    },
                    onHistory: { up in chat.historyStep(up: up, currentDraft: draft) },
                    onTypedEdit: { chat.resetHistoryNavigation() },
                    onSubmit: send
                )
                .padding(.horizontal, 6).padding(.top, 4)
                .help(L.text("Return to send · Shift+Return for new line · Tab fills the suggested prompt · Up/Down recalls sent messages",
                             "回车发送 · Shift+回车换行 · 空框按 Tab 补全建议 · ↑/↓ 翻阅历史输入"))

                HStack(spacing: 6) {
                    composerFooterStatus
                    Spacer(minLength: 4)
                    if chat.sending {
                        Button { chat.stop(model) } label: {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundStyle(Theme.critical)
                                .frame(width: 26, height: 26)
                                .background(Theme.critical.opacity(0.14), in: Circle())
                                .overlay(Circle().stroke(Theme.critical.opacity(0.35), lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                        .helpAndLabel(L.text("Stop this answer", "停止本次回答"))
                    } else {
                        Button(action: send) {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 12, weight: .bold))
                                .foregroundStyle(canSend ? Color.white : Theme.mutedText)
                                .frame(width: 26, height: 26)
                                .background(canSend ? Theme.accentFill : Theme.hairline.opacity(0.7),
                                            in: Circle())
                        }
                        .buttonStyle(.plain)
                        .disabled(!canSend)
                        .helpAndLabel(L.text("Send (Return)", "发送 (回车)"))
                    }
                }
                .padding(.horizontal, 10).padding(.bottom, 7)
            }
            .background(Theme.inset,
                        in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(composerFocused ? Theme.accent : Theme.hairline,
                                  lineWidth: 1)
                    .allowsHitTesting(false)
            )
            .padding(.horizontal, 12).padding(.vertical, 10)
        }
        .background(Theme.card)
    }

    @ViewBuilder
    private var composerFooterStatus: some View {
        if chat.sending, let started = chat.turnStartedAt {
            AssistantWorkingClock(
                started: started,
                activity: chat.currentActivity.isEmpty
                    ? L.text("Working…", "处理中…")
                    : chat.currentActivity
            )
        } else if chat.usageIn > 0 || chat.usageOut > 0 {
            Text(L.text("\(chat.usageIn.formatted()) in · \(chat.usageOut.formatted()) out",
                        "\(chat.usageIn.formatted()) 输入 · \(chat.usageOut.formatted()) 输出"))
                .font(.system(size: 10.5).monospacedDigit())
                .foregroundStyle(Theme.mutedText)
                .lineLimit(1)
        } else {
            Text(L.text("⇥ Tab completes · ↑↓ history",
                        "⇥ Tab 补全 · ↑↓ 历史"))
                .font(.system(size: 10.5))
                .foregroundStyle(.tertiary)
                .lineLimit(1)
        }
    }

    private func chooseAutoSaveFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = L.text("Use this folder", "使用此文件夹")
        if !chat.saveFolder.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: chat.saveFolder)
        }
        if panel.runModal() == .OK, let url = panel.url {
            chat.updateSaveFolder(url.path, model)
        }
    }

    private func send() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !chat.sending,
              chat.provider != nil,
              !(chat.provider?.isServer == true && chat.model.isEmpty) else { return }
        draft = ""
        chat.send(model, text, typed: true)
    }
}

// MARK: - Small shared surfaces

private extension View {
    /// A card floating on the assistant column's canvas.
    func assistantCard() -> some View {
        background(Theme.card, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Theme.hairline, lineWidth: 1)
                    .allowsHitTesting(false)
            )
    }

    /// A tooltip that is also what VoiceOver reads.
    func helpAndLabel(_ text: String) -> some View {
        help(text).accessibilityLabel(text)
    }
}

struct AssistantErrorBanner: View {
    let message: String

    var body: some View {
        Label(message, systemImage: "exclamationmark.triangle.fill")
            .foregroundStyle(Theme.critical)
            .font(.callout)
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.critical.opacity(0.08),
                        in: RoundedRectangle(cornerRadius: Theme.controlRadius))
    }
}

// MARK: - API Key & Base URL popover

private struct AssistantConnectionPopover: View {
    @Bindable var model: AppModel
    @Environment(\.dismiss) private var dismiss

    private var L: Language { model.language }
    private var chat: ChatModel { model.assistantChat }

    var body: some View {
        let provID = chat.provider?.id ?? ""
        let forwarded = chat.provider?.isForwarded == true
        let hasStoredKey = chat.hasSavedKey(for: provID)
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: hasStoredKey || forwarded ? "key.fill" : "key")
                    .foregroundStyle(hasStoredKey || forwarded ? Theme.good : Theme.accent)
                Text((chat.provider?.label ?? provID) + " — "
                     + L.text("Connection & Key", "连接与密钥"))
                    .font(.headline)
            }
            if forwarded {
                Text(L.text("This cluster's models are forwarded agents: the address is found at each message. Leave the key blank to use the one the forward keeps.",
                            "此集群的模型由转发智能体提供，地址会在每次发送时自动查找。密钥留空即使用转发端保存的密钥。"))
                    .font(.caption).foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
            } else if hasStoredKey && chat.apiKey.isEmpty {
                Label(L.text("Key stored in macOS Keychain / environment",
                             "已在 macOS 钥匙串或环境中保存密钥"),
                      systemImage: "checkmark.circle.fill")
                    .font(.caption).foregroundStyle(Theme.good)
            }
            SecureField(forwarded
                        ? L.text("API key override (optional)", "覆盖 API 密钥（可选）")
                        : (hasStoredKey
                           ? L.text("New API key (updates Keychain)", "新 API 密钥（更新钥匙串）")
                           : L.text("API key (saved to macOS Keychain)", "API 密钥（存入钥匙串）")),
                        text: Binding(
                            get: { chat.apiKey },
                            set: { chat.apiKey = $0; chat.resetSession() }))
                .textFieldStyle(.roundedBorder)
            if !forwarded {
                TextField(L.text("Base URL (leave empty for provider default)",
                                 "基础地址（留空使用默认地址）"),
                          text: Binding(
                              get: { chat.baseURL },
                              set: { chat.baseURL = $0; chat.resetSession() }))
                    .textFieldStyle(.roundedBorder)
            }
            HStack {
                Button(L.text("Close", "关闭")) { dismiss() }
                Spacer()
                Button(L.text("Save & refresh", "保存并刷新")) {
                    chat.persistProviderConnection(model)
                    Task { await chat.loadModels(model) }
                    dismiss()
                }
                .prominent()
                .controlSize(.small)
            }
        }
        .padding(14)
        .frame(width: 340)
    }
}

// MARK: - Expandable tool call step row

private struct AssistantStepRow: View {
    let step: AssistantStep
    let zoom: Double
    @State private var expanded = false

    private var dotColor: Color {
        if step.isError { return Theme.critical }
        if step.completed { return Theme.good }
        return Theme.mutedText
    }

    private var canExpand: Bool {
        !step.output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        let showOutput = step.isError ? !step.output.isEmpty : (expanded && canExpand)
        VStack(alignment: .leading, spacing: 4) {
            Button {
                if canExpand && !step.isError {
                    expanded.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Text("●")
                        .font(.system(size: max(7, 8.5 + CGFloat(zoom))))
                        .foregroundStyle(dotColor)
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
                    if canExpand && !step.isError {
                        Image(systemName: expanded ? "chevron.down" : "chevron.right")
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

            if showOutput {
                ScrollView(.horizontal, showsIndicators: false) {
                    Text(step.output)
                        .font(AssistantTypography.monoFont(size: max(8.5, 10.5 + CGFloat(zoom))))
                        .foregroundStyle(step.isError ? Theme.critical : Theme.mutedText)
                        .textSelection(.enabled)
                        .padding(8)
                }
                .frame(maxHeight: 160)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Theme.inset.opacity(0.55),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(step.isError ? Theme.critical.opacity(0.3) : Theme.hairline,
                                      lineWidth: 0.75)
                )
            }
        }
    }
}

// MARK: - Server catalogue popover

struct AssistantCatalogueView: View {
    @Bindable var model: AppModel

    private var L: Language { model.language }
    private var chat: ChatModel { model.assistantChat }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Circle().fill(dot).frame(width: 8, height: 8)
                Text(title).font(.headline)
                Spacer()
                if chat.readingModels { ProgressView().controlSize(.small) }
                Button { Task { await chat.loadModels(model) } } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .disabled(chat.readingModels)
                .helpAndLabel(L.text("Read the models again", "重新读取模型"))
            }
            if let address = chat.catalogue?.baseURL ?? chat.provider?.address, !address.isEmpty {
                Text(address)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            if let e = chat.catalogue?.error, !e.isEmpty {
                Text(e).font(.caption).foregroundStyle(Theme.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            if chat.modelChoices.isEmpty {
                Text(chat.provider?.isForwarded == true
                     ? L.text("No model is forwarded from this cluster now. Start one with the forward agent, then read again.",
                              "此集群当前没有转发模型。先用转发智能体启动一个，再重新读取。")
                     : L.text("The server offers no model at this address. Check that it is running, and that the address is its OpenAI-compatible /v1 endpoint.",
                              "此地址的服务器没有提供模型。请确认它正在运行，且地址是其 OpenAI 兼容的 /v1 端点。"))
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(chat.modelChoices, id: \.name) { row($0) }
                    }
                }
                .frame(maxHeight: 320)
            }
            Text(L.text("A server's list is its own /v1/models. An entry that no longer answers is shown, not hidden, so a tunnel that died says why.",
                        "服务器列表来自其自身的 /v1/models。已无响应的条目仍会显示，以便看出隧道已断开的原因。"))
                .font(.caption2).foregroundStyle(.tertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(12)
        .frame(width: 400)
    }

    private var title: String {
        let name = chat.provider?.label ?? ""
        if chat.readingModels { return L.text("Reading models…", "正在读取模型…") }
        let n = chat.modelChoices.count
        return name + " · " + (n == 1 ? L.text("1 model", "1 个模型")
                                       : L.text("\(n) models", "\(n) 个模型"))
    }

    private var dot: Color {
        if chat.readingModels { return Theme.mutedText }
        guard let c = chat.catalogue else { return Theme.mutedText }
        return c.ok == true ? Theme.good : Theme.warning
    }

    private func row(_ m: AssistantModel) -> some View {
        Button {
            chat.model = m.name
            chat.onModelChange()
            chat.persistCurrentSelection(model)
        } label: {
            HStack(spacing: 8) {
                Image(systemName: chat.model == m.name ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(chat.model == m.name ? Theme.accent : Theme.mutedText)
                VStack(alignment: .leading, spacing: 1) {
                    Text(m.label)
                        .font(.callout).lineLimit(1).truncationMode(.middle)
                    HStack(spacing: 6) {
                        if let d = m.detail {
                            Text(d).font(.system(.caption2, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                        if m.alive == false {
                            Text(L.text("not answering", "无响应"))
                                .font(.caption2).foregroundStyle(Theme.warning)
                        }
                        if !m.efforts.isEmpty {
                            Text(m.efforts.joined(separator: "/"))
                                .font(.caption2).foregroundStyle(.tertiary)
                        }
                    }
                }
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
            .padding(.vertical, 3).padding(.horizontal, 4)
        }
        .buttonStyle(.plain)
        .help(m.name)
    }
}

// MARK: - Custom OpenAI-compatible server sheet

private struct AssistantCustomServerSheet: View {
    @Bindable var model: AppModel
    @Environment(\.dismiss) private var dismiss

    @State private var name = ""
    @State private var address = ""
    @State private var apiKey = ""
    @State private var statusError: String?

    private var L: Language { model.language }
    private var chat: ChatModel { model.assistantChat }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L.text("Custom OpenAI-compatible servers",
                        "自定义 OpenAI 兼容服务器"))
                .font(.headline)
            Text(L.text("Add a local tunnel, vLLM / SGLang / LiteLLM endpoint, or lab server. Saved in ~/.normet/assistant.json; keys go into macOS Keychain, whose normet service the Qt assistant shares.",
                        "添加本地隧道、vLLM / SGLang / LiteLLM 端点或实验室服务器。配置保存在 ~/.normet/assistant.json；密钥存入 macOS 钥匙串，Qt 助手共用同一 normet 服务。"))
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if !chat.savedServers.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(chat.savedServers.keys.sorted(), id: \.self) { srv in
                        if let entry = chat.savedServers[srv] {
                            HStack {
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(srv).font(.callout.weight(.medium))
                                    Text(entry.address)
                                        .font(.system(.caption2, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button(L.text("Edit", "编辑")) {
                                    name = srv
                                    address = entry.address
                                }
                                .controlSize(.small)
                                Button(role: .destructive) {
                                    Task { await chat.removeServer(srv, model) }
                                } label: {
                                    Image(systemName: "trash")
                                }
                                .buttonStyle(.borderless)
                            }
                            .padding(6)
                            .well(radius: Theme.controlRadius)
                        }
                    }
                }
            }

            Divider()
            TextField(L.text("Server name (e.g. lab-vllm)", "服务器名称（如 lab-vllm）"),
                      text: $name)
                .textFieldStyle(.roundedBorder)
            TextField(L.text("Base URL (e.g. http://127.0.0.1:8080/v1)",
                             "接口地址（如 http://127.0.0.1:8080/v1）"),
                      text: $address)
                .textFieldStyle(.roundedBorder)
            SecureField(L.text("API key (optional, stored in Keychain)",
                               "API 密钥（可选，存入钥匙串）"),
                        text: $apiKey)
                .textFieldStyle(.roundedBorder)

            if let statusError {
                Text(statusError).font(.caption).foregroundStyle(Theme.critical)
            }

            HStack {
                Button(L.text("Close", "关闭")) { dismiss() }
                Spacer()
                Button(L.text("Save server", "保存服务器")) { saveServer() }
                    .prominent()
                    .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty
                              || address.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(16)
        .frame(width: 420)
    }

    private func saveServer() {
        statusError = nil
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanAddr = address.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            do {
                try await chat.saveServer(
                    name: cleanName, address: cleanAddr, key: cleanKey, app: model)
                dismiss()
            } catch {
                statusError = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
            }
        }
    }
}

// MARK: - Save card

private struct AssistantSaveCard: View {
    @Bindable var model: AppModel
    let messageID: UUID
    let index: Int
    let save: AssistantSave
    @State private var failure: String?
    @State private var saving = false

    private var L: Language { model.language }
    private var chat: ChatModel { model.assistantChat }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "square.and.arrow.down")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Save what is on screen", "保存当前结果"))
                    .font(.callout).fontWeight(.semibold)
            }
            Text(L.text("To save: ", "待保存：") + itemsLine)
                .font(.caption).fixedSize(horizontal: false, vertical: true)
            if !save.reasons.isEmpty {
                Text(MarkdownText.inline(save.reasons, bodySize: max(10.5, baseFontSize - 1.5),
                                         codeSize: max(9, baseFontSize - 2.5)))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let failure {
                Text(failure).font(.caption2).foregroundStyle(Theme.critical).lineLimit(3)
            } else if let note = save.savedNote {
                Text(note).font(.caption2).foregroundStyle(Theme.good)
                    .fixedSize(horizontal: false, vertical: true)
            }
            let revealTarget = save.savedFolder.isEmpty ? save.autoFolder : save.savedFolder
            if save.carriedOut {
                HStack(spacing: 8) {
                    Label(L.text("Saved automatically (full automatic is on)",
                                 "已自动保存（全自动开启）"),
                          systemImage: "bolt.fill")
                        .font(.caption2).foregroundStyle(Theme.good)
                    Spacer(minLength: 4)
                    if !revealTarget.isEmpty {
                        Button(L.text("Reveal folder", "打开文件夹")) {
                            revealInFinder(revealTarget)
                        }
                        .controlSize(.mini)
                    }
                }
            } else if save.applied {
                HStack(spacing: 8) {
                    Label(L.text("Saved", "已保存"), systemImage: "checkmark.circle.fill")
                        .font(.caption2).foregroundStyle(Theme.good)
                    Spacer(minLength: 4)
                    if !revealTarget.isEmpty {
                        Button(L.text("Reveal folder", "打开文件夹")) {
                            revealInFinder(revealTarget)
                        }
                        .controlSize(.mini)
                    }
                }
            } else {
                Button(L.text("Choose a folder and save…", "选择文件夹并保存…")) {
                    pickFolder()
                }
                .controlSize(.small)
                .disabled(saving)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .assistantCard()
    }

    private var baseFontSize: CGFloat { max(9, 13 + CGFloat(chat.textZoom)) }

    private var itemsLine: String {
        let joiner = model.language == .chinese ? "、" : ", "
        return save.items.map { item in
            switch item {
            case "report": return L.text("the report", "报告")
            case "results": return L.text("the result tables", "结果表")
            case "script": return L.text("the shell script", "命令脚本")
            case "session": return L.text("the session", "会话文件")
            default: return item
            }
        }.joined(separator: joiner)
    }

    private func pickFolder() {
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
                let written = try await chat.saveItems(save, folder: url.path, app: model)
                let names = written.map { ($0 as NSString).lastPathComponent }
                let note = names.isEmpty
                    ? L.text("Saved.", "已保存。")
                    : L.text("Wrote " + names.joined(separator: ", ") + ".",
                             "已写出 " + names.joined(separator: "、") + "。")
                chat.recordSaveReceipt(
                    messageID: messageID, index: index, folder: url.path,
                    writtenCount: written.count, note: note, app: model)
            } catch {
                failure = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
            }
            saving = false
        }
    }
}

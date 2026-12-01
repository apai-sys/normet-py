import SwiftUI

/// The assistant's column, designed with the sibling apps': a header naming the agent
/// and what the answers are given, a transcript of Markdown answers, and a composer
/// that holds its shape while a question is being answered.
struct AssistantPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        VStack(spacing: 0) {
            header
            Rule()
            transcript
            Rule()
            composer
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.canvas)
        .foregroundStyle(Theme.text)
        .tint(Theme.accent)
        // Keyed on the connection: the column appears with the window, which is
        // before the bridge has answered, so a task that ran once stayed empty.
        .task(id: model.info?.version) {
            guard model.isConnected else { return }
            await model.loadAssistantInfo()
            await model.loadAssistantProviders()
        }
        // The agent changed: read what it serves now, as the window does.
        .task(id: model.assistantProviderId) {
            await model.loadAssistantModels()
        }
    }

    // MARK: Header

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                IconTile(symbol: "sparkles", size: 28)
                VStack(alignment: .leading, spacing: 1) {
                    Text(language.text("AI assistant", "AI 助手")).font(.headline)
                    Text(agentSummary)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                Spacer(minLength: 0)
                Button {
                    model.newChat()
                } label: {
                    Image(systemName: "square.and.pencil")
                }
                .buttonStyle(.borderless)
                .disabled(model.messages.isEmpty)
                .help(language.text("New chat", "新对话"))
                .accessibilityLabel(language.text("New chat", "新对话"))
            }
            agents
            statusRow
        }
        .padding(12)
        .background(.bar)
    }

    private var agentSummary: String {
        if model.assistantModel.isEmpty || model.assistantModel.hasSuffix(":") {
            return language.text("No model chosen", "未选择模型")
        }
        return model.assistantModel
    }

    private var provider: AssistantProvider? {
        model.assistantProviders.first { $0.id == model.assistantProviderId }
    }

    /// The agent, its model and its effort.
    @ViewBuilder
    private var agents: some View {
        if model.assistantProviders.isEmpty {
            HStack(spacing: 6) {
                TextField("provider:model", text: $model.assistantModel)
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .onSubmit { model.assistantConfigured = !model.assistantModel.isEmpty }
                refreshButton
            }
        } else {
            VStack(spacing: 6) {
                Picker(
                    language.text("Agent", "智能体"),
                    selection: Binding(
                        get: { model.assistantProviderId },
                        set: { model.selectProvider($0) })
                ) {
                    ForEach(model.assistantProviders) { provider in
                        Text(label(for: provider)).tag(provider.id)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: .infinity, alignment: .leading)
                HStack(spacing: 6) {
                    if !model.assistantProviderModels.isEmpty {
                        Picker(
                            language.text("Model", "模型"),
                            selection: Binding(
                                get: { model.assistantModel },
                                set: {
                                    model.assistantModel = $0
                                    model.assistantEffort = "auto"
                                })
                        ) {
                            ForEach(model.assistantProviderModels) { entry in
                                Text(short(entry.label)).tag(entry.name)
                            }
                        }
                        .labelsHidden()
                        .frame(maxWidth: .infinity)
                    } else {
                        TextField(language.text("model", "模型"), text: $model.assistantModel)
                            .textFieldStyle(.roundedBorder)
                            .font(.callout.monospaced())
                    }
                    if model.assistantEfforts.count > 1 {
                        Picker(
                            language.text("Effort", "推理强度"), selection: $model.assistantEffort
                        ) {
                            ForEach(model.assistantEfforts, id: \.self) { Text($0).tag($0) }
                        }
                        .labelsHidden()
                        .frame(maxWidth: 96)
                        .help(
                            language.text(
                                "The reasoning effort to ask the model for", "向模型请求的推理强度"))
                    }
                    if model.assistantReadingModels {
                        ProgressView().controlSize(.small)
                    }
                    refreshButton
                }
            }
            if !model.assistantCatalogueError.isEmpty {
                Label(model.assistantCatalogueError, systemImage: "info.circle")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .truncationMode(.middle)
                    .help(model.assistantCatalogueError)
            }
        }
    }

    private var refreshButton: some View {
        Button {
            Task {
                await model.loadAssistantProviders()
                await model.loadAssistantModels(refresh: true)
            }
        } label: {
            Image(systemName: "arrow.clockwise")
        }
        .buttonStyle(.borderless)
        .help(language.text("Read the agents and models again", "重新读取可用的智能体与模型"))
        .accessibilityLabel(language.text("Refresh agents", "刷新智能体"))
    }

    /// What will answer, whether its key is there, and what it is asked about.
    private var statusRow: some View {
        Flow(spacing: 6) {
            if let provider {
                Chip(
                    text: provider.label,
                    symbol: provider.kind == "hpc" ? "network" : "cpu")
                if provider.kind == "api" && !provider.keySet && model.assistantKey.isEmpty {
                    Pill(
                        text: language.text("no key", "无密钥"), tone: .warning,
                        symbol: "key.slash")
                }
            }
            Chip(text: contextLabel, symbol: "paperclip")
                .help(
                    language.text(
                        "The table and target the assistant is given", "助手所获知的表格与目标"))
        }
    }

    /// A provider as the picker says it: a cluster is marked, and one whose key is
    /// missing says so — a local server without a key is normal, a cloud one is not
    /// configured.
    private func label(for provider: AssistantProvider) -> String {
        switch provider.kind {
        case "hpc": return provider.label + " (hpc-agent)"
        case "local": return provider.label
        case "cli": return provider.installed ? provider.label : provider.label + " — not installed"
        default: return provider.keySet ? provider.label : provider.label + " — no key"
        }
    }

    /// `bede:hf.co/unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL` reads as its last part.
    private func short(_ name: String) -> String {
        let parts = name.split(separator: ":", omittingEmptySubsequences: false)
        return parts.count > 2 ? String(parts.last ?? "") : name
    }

    /// What the next question is asked about: the table and the target, which is what
    /// the engine's tools see.
    private var contextLabel: String {
        guard let table = model.table else { return language.text("no table", "未载入表格") }
        let name = (table.source as NSString).lastPathComponent
        return model.target.isEmpty ? name : "\(name) · \(model.target)"
    }

    // MARK: Transcript

    /// The key and the address, for a provider whose own are not in the environment.
    @ViewBuilder
    private var credentials: some View {
        if let provider, provider.kind == "api" {
            VStack(alignment: .leading, spacing: 6) {
                SecureField(
                    language.text("API key (for this agent)", "API 密钥（此智能体）"),
                    text: $model.assistantKey
                )
                .textFieldStyle(.roundedBorder)
                TextField(
                    language.text("Base URL (optional)", "基础地址（可选）"),
                    text: $model.assistantBaseURL
                )
                .textFieldStyle(.roundedBorder)
                .font(.callout.monospaced())
            }
            .padding(12)
            .surface(radius: Theme.controlRadius)
        }
    }

    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    credentials
                    if model.messages.isEmpty { welcome }
                    ForEach(model.messages) { message in bubble(message) }
                    Color.clear.frame(height: 1).id("bottom")
                }
                .padding(12)
            }
            .onChange(of: model.messages.last?.text) { _, _ in
                withAnimation { proxy.scrollTo("bottom", anchor: .bottom) }
            }
        }
    }

    private var suggestions: [String] {
        [
            language.text("Inspect the open table", "查看当前表格"),
            language.text("Which covariates should I use?", "应该选哪些协变量？"),
            language.text("Read the trend in the normalised series", "解读归一化序列的趋势"),
        ]
    }

    private var welcome: some View {
        VStack(spacing: 14) {
            IconTile(symbol: "sparkles", size: 48)
            VStack(spacing: 6) {
                Text(language.text("Ask about your data", "向助手提问"))
                    .font(.title3.weight(.semibold))
                Text(
                    language.text(
                        "It uses the engine's tools — inspect the table, read a result, run a trend — and quotes the numbers they return.",
                        "它会调用引擎的工具——查看表格、读取结果、跑趋势——并引用这些工具返回的数字。")
                )
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
            }
            if model.table == nil {
                Label(
                    language.text(
                        "Open a table first so it has something to read.", "先打开一张表，让它有内容可读。"),
                    systemImage: "tablecells"
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            VStack(spacing: 6) {
                ForEach(suggestions, id: \.self) { suggestion in
                    Button {
                        model.draft = suggestion
                    } label: {
                        HStack {
                            Text(suggestion)
                                .multilineTextAlignment(.leading)
                            Spacer(minLength: 8)
                            Image(systemName: "arrow.up.left")
                                .font(.caption)
                                .foregroundStyle(.tertiary)
                        }
                        .font(.callout)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .surface(radius: Theme.controlRadius)
                }
            }
            if !model.assistantConfigured {
                Notice(setupHint, tone: .warning)
                    .font(.caption)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 8)
    }

    private var setupHint: String {
        if let provider, provider.models.isEmpty {
            return language.text(
                "This agent offers no model right now — start one (hpc-agent for a cluster) and press the refresh button, or name a provider:model.",
                "此智能体当前没有可用的模型——先启动一个（集群用 hpc-agent），再点刷新按钮，或直接填写 provider:model。")
        }
        return language.text(
            "Name the model this agent serves (for an API: provider:model), and give it its key.",
            "填写此智能体提供的模型（API 服务写作 provider:model），并提供对应密钥。")
    }

    private func bubble(_ message: ChatMessage) -> some View {
        let mine = message.role == .user
        return VStack(alignment: mine ? .trailing : .leading, spacing: 6) {
            if !message.steps.isEmpty {
                Flow(spacing: 5) {
                    ForEach(Array(message.steps.enumerated()), id: \.offset) { _, step in
                        Pill(
                            text: step,
                            tone: step.hasSuffix("✗") || message.failed ? .critical : .accent,
                            symbol: "wrench.and.screwdriver")
                    }
                }
            }
            HStack(spacing: 0) {
                if mine { Spacer(minLength: 28) }
                Group {
                    if mine {
                        Text(message.text)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if message.text.isEmpty {
                        ProgressView().controlSize(.small)
                    } else {
                        MarkdownText(text: message.text)
                            .foregroundStyle(message.failed ? Theme.critical : Theme.text)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .background(
                    mine ? Theme.accentWash : Theme.card,
                    in: RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                )
                .overlay {
                    if !mine {
                        RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                            .strokeBorder(Theme.hairline)
                    }
                }
                if !mine { Spacer(minLength: 12) }
            }
        }
        .frame(maxWidth: .infinity, alignment: mine ? .trailing : .leading)
    }

    // MARK: Composer

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField(
                language.text("Message the assistant…", "给助手发消息…"), text: $model.draft,
                axis: .vertical
            )
            .textFieldStyle(.plain)
            .lineLimit(1...5)
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .surface(radius: 16)
            .onSubmit { Task { await model.sendMessage() } }
            if model.assistantSending {
                Button {
                    model.stopAssistant()
                } label: {
                    Image(systemName: "stop.circle.fill").font(.system(size: 26))
                }
                .buttonStyle(.plain)
                .foregroundStyle(Theme.accent)
                .help(language.text("Stop this answer", "停止本次回答"))
                .accessibilityLabel(language.text("Stop", "停止"))
            } else {
                let empty = model.draft.trimmingCharacters(in: .whitespaces).isEmpty
                Button {
                    Task { await model.sendMessage() }
                } label: {
                    Image(systemName: "arrow.up.circle.fill").font(.system(size: 26))
                }
                .buttonStyle(.plain)
                .foregroundStyle(empty ? Color.secondary.opacity(0.5) : Theme.accent)
                .disabled(empty)
                .help(language.text("Send", "发送"))
                .accessibilityLabel(language.text("Send", "发送"))
            }
        }
        .padding(10)
        .background(.bar)
    }
}

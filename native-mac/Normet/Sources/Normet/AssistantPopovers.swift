import AppKit
import SwiftUI

// MARK: - Connection & model popover

struct AssistantConnectionPopover: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    let chat: ChatModel

    @State private var keyDraft = ""
    @State private var urlDraft = ""
    @State private var modelDraft = ""

    private var L: Language { app.language }

    var body: some View {
        let provID = chat.provider?.id ?? ""
        let forwarded = chat.provider?.isForwarded == true
        let hasStoredKey = chat.hasSavedKey(for: provID)
        let defaultAddr = chat.provider?.address ?? ""

        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: hasStoredKey || forwarded ? "key.fill" : "key")
                    .foregroundStyle(hasStoredKey || forwarded ? Theme.good : Theme.accent)
                Text((chat.provider?.label ?? provID) + " — "
                     + L.text("Connection & Model", "连接与模型"))
                    .font(.headline)
            }
            if forwarded {
                Text(L.text("This cluster's models are hpc-agent's forwards: the address is resolved on each message. Leave the key blank to use the one hpc-agent keeps.",
                            "此集群的模型由 hpc-agent 转发，地址会在每次发送时自动查找。密钥留空即使用 hpc-agent 保存的密钥。"))
                    .font(.caption).foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
            } else if hasStoredKey && keyDraft.isEmpty {
                HStack(spacing: 6) {
                    Label(L.text("Key stored in macOS Keychain / environment",
                                 "已在 macOS 钥匙串或环境中保存密钥"),
                          systemImage: "checkmark.circle.fill")
                        .font(.caption).foregroundStyle(Theme.good)
                    Spacer()
                    Button(L.text("Clear key", "清除密钥"), role: .destructive) {
                        chat.persistProviderConnection(app, clearKey: true)
                        keyDraft = ""
                    }
                    .controlSize(.mini)
                }
            }
            SecureField(forwarded
                        ? L.text("API key override (optional)", "覆盖 API 密钥（可选）")
                        : (hasStoredKey
                           ? L.text("New API key (updates Keychain)", "新 API 密钥（更新钥匙串）")
                           : L.text("API key (saved to macOS Keychain)", "API 密钥（存入钥匙串）")),
                        text: $keyDraft)
                .textFieldStyle(.roundedBorder)
                .onSubmit { saveAndRefresh() }

            if !forwarded {
                VStack(alignment: .leading, spacing: 3) {
                    TextField(defaultAddr.isEmpty
                              ? L.text("Base URL (OpenAI-compatible /v1)",
                                       "接口地址（OpenAI 兼容 /v1）")
                              : defaultAddr,
                              text: $urlDraft)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit { saveAndRefresh() }
                    if !defaultAddr.isEmpty {
                        Text(L.text("Leave empty for default: \(defaultAddr)",
                                    "留空则使用默认地址：\(defaultAddr)"))
                            .font(.caption2).foregroundStyle(Theme.mutedText)
                            .lineLimit(1).truncationMode(.middle)
                    }
                }
            }

            VStack(alignment: .leading, spacing: 3) {
                TextField(L.text("Model ID (optional manual override)",
                                 "模型名称（可选手动指定）"),
                          text: $modelDraft)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { saveAndRefresh() }
                Text(L.text("Useful when a server or gateway does not expose /models.",
                            "当服务器或网关未开放 /models 接口时可直接输入模型 ID。"))
                    .font(.caption2).foregroundStyle(Theme.mutedText)
            }

            HStack {
                Button(L.text("Close", "关闭")) { dismiss() }
                Spacer()
                Button(L.text("Save & refresh", "保存并刷新")) { saveAndRefresh() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
            }
        }
        .padding(14)
        .frame(width: 356)
        .onAppear {
            keyDraft = chat.apiKey
            urlDraft = chat.baseURL
            modelDraft = chat.model
        }
    }

    private func saveAndRefresh() {
        let trimmedURL = urlDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedKey = keyDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedModel = modelDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let urlChanged = trimmedURL != chat.baseURL
        let modelChanged = !trimmedModel.isEmpty && trimmedModel != chat.model
        chat.apiKey = trimmedKey
        chat.baseURL = trimmedURL
        if modelChanged {
            chat.model = trimmedModel
            chat.onModelChange(app: app)
        } else if urlChanged {
            chat.resetSession()
        }
        chat.persistProviderConnection(app)
        chat.persistCurrentSelection(app)
        Task { await chat.loadModels(app) }
        dismiss()
    }
}

// MARK: - Server / cluster catalogue popover

struct AssistantCatalogueView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    let chat: ChatModel

    @State private var filterText = ""

    private var L: Language { app.language }

    private var filteredModels: [AssistantModel] {
        let q = filterText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return chat.modelChoices }
        return chat.modelChoices.filter {
            $0.name.lowercased().contains(q)
                || ($0.label.lowercased().contains(q))
                || ($0.detail?.lowercased().contains(q) == true)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Circle().fill(dot).frame(width: 8, height: 8)
                Text(title).font(.headline)
                Spacer()
                if chat.readingModels { ProgressView().controlSize(.small) }
                Button { Task { await chat.loadModels(app) } } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .disabled(chat.readingModels)
                .helpAndLabel(L.text("Read the models again", "重新读取模型"))
            }
            if let address = chat.catalogue?.baseURL ?? chat.provider?.address, !address.isEmpty {
                Text(address)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(Theme.mutedText)
                    .textSelection(.enabled)
            }
            if let e = chat.catalogue?.error, !e.isEmpty {
                Text(e).font(.caption).foregroundStyle(Theme.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if chat.modelChoices.count > 6 {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.caption).foregroundStyle(Theme.mutedText)
                    TextField(L.text("Filter models…", "筛选模型…"), text: $filterText)
                        .textFieldStyle(.plain)
                        .font(.callout)
                    if !filterText.isEmpty {
                        Button { filterText = "" } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(Theme.mutedText)
                        }
                        .buttonStyle(.borderless)
                        .helpAndLabel(L.text("Clear filter", "清空筛选"))
                    }
                }
                .padding(.horizontal, 8).padding(.vertical, 5)
                .background(Theme.inset,
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            Divider()
            if chat.modelChoices.isEmpty {
                Text(chat.provider?.isForwarded == true
                     ? L.text("No model is forwarded from this cluster now. Start one with hpc-agent (hpc-agent --cluster … start), then read again.",
                              "此集群当前没有转发模型。请先用 hpc-agent 启动转发（hpc-agent --cluster … start），再重新读取。")
                     : L.text("No models returned at this address. Check that the server is running and exposes its OpenAI-compatible /v1 endpoint, or type a model ID in Connection & Model.",
                              "此地址未返回模型列表。请确认服务器正在运行且为 OpenAI 兼容 /v1 端点，或在“连接与模型”中手动输入模型 ID。"))
                    .font(.callout).foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
            } else if filteredModels.isEmpty {
                Text(L.text("No models match \"\(filterText)\".",
                            "没有匹配“\(filterText)”的模型。"))
                    .font(.callout).foregroundStyle(Theme.mutedText)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(filteredModels, id: \.name) { row($0) }
                    }
                }
                .frame(maxHeight: 320)
            }
            Text(L.text("A server's list is its own /v1/models; a cluster's is hpc-agent's forwards. Entries that no longer answer stay visible so a dead tunnel says why.",
                        "服务器列表来自其自身的 /v1/models；集群列表来自 hpc-agent 的转发。已无响应的条目仍会显示，便于排查隧道断开。"))
                .font(.caption2).foregroundStyle(Theme.mutedText)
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
            if chat.model != m.name {
                chat.model = m.name
                chat.onModelChange(app: app)
                chat.persistCurrentSelection(app)
            }
            dismiss()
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
                                .foregroundStyle(Theme.mutedText)
                        }
                        if m.alive == false {
                            Text(L.text("not answering", "无响应"))
                                .font(.caption2).foregroundStyle(Theme.warning)
                        }
                        if !m.efforts.isEmpty {
                            Text(m.efforts.joined(separator: "/"))
                                .font(.caption2).foregroundStyle(Theme.mutedText.opacity(0.8))
                        }
                    }
                }
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
            .padding(.vertical, 3).padding(.horizontal, 4)
        }
        .buttonStyle(.plain)
        .disabled(chat.sending)
        .help(m.name)
    }
}

// MARK: - Custom server sheet

struct AssistantCustomServerSheet: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    let chat: ChatModel

    @State private var name = ""
    @State private var address = ""
    @State private var defaultModel = ""
    @State private var apiKey = ""
    @State private var needsKey = false
    @State private var saving = false
    @State private var statusError: String?

    private var L: Language { app.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L.text("Custom OpenAI-compatible servers",
                        "自定义 OpenAI 兼容服务器"))
                .font(.headline)
            Text(L.text("Add a local tunnel, Ollama / vLLM / SGLang / LiteLLM endpoint, or lab server. Saved in ~/.normet/assistant.json and shared with the Qt window; keys go into macOS Keychain.",
                        "添加本地隧道、Ollama / vLLM / SGLang / LiteLLM 端点或实验室服务器。配置保存在 ~/.normet/assistant.json 并与 Qt 版共享；密钥存入 macOS 钥匙串。"))
                .font(.caption).foregroundStyle(Theme.mutedText)

            if !chat.savedServers.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(chat.savedServers.keys.sorted(), id: \.self) { srv in
                            if let entry = chat.savedServers[srv] {
                                HStack {
                                    VStack(alignment: .leading, spacing: 1) {
                                        HStack(spacing: 5) {
                                            Text(srv).font(.callout.weight(.medium))
                                            if entry.key {
                                                Image(systemName: "key.fill")
                                                    .font(.caption2)
                                                    .foregroundStyle(Theme.good)
                                            }
                                        }
                                        Text(entry.address)
                                            .font(.system(.caption2, design: .monospaced))
                                            .foregroundStyle(Theme.mutedText)
                                    }
                                    Spacer()
                                    Button(L.text("Edit", "编辑")) {
                                        name = srv
                                        address = entry.address
                                        apiKey = ""
                                        needsKey = entry.key
                                    }
                                    .controlSize(.small)
                                    Button(role: .destructive) {
                                        removeServer(srv)
                                    } label: {
                                        Image(systemName: "trash")
                                    }
                                    .buttonStyle(.borderless)
                                    .helpAndLabel(L.text("Remove server", "删除服务器"))
                                }
                                .padding(6)
                                .background(Theme.inset,
                                            in: RoundedRectangle(cornerRadius: 8,
                                                                 style: .continuous))
                            }
                        }
                    }
                }
                .frame(maxHeight: 160)
            }

            Divider()
            TextField(L.text("Server name (e.g. ollama or lab-vllm)",
                             "服务器名称（如 ollama 或 lab-vllm）"),
                      text: $name)
                .textFieldStyle(.roundedBorder)
            TextField(L.text("Base URL (e.g. http://127.0.0.1:11434/v1)",
                             "接口地址（如 http://127.0.0.1:11434/v1）"),
                      text: $address)
                .textFieldStyle(.roundedBorder)
            TextField(L.text("Default model ID (optional)",
                             "默认模型 ID（可选）"),
                      text: $defaultModel)
                .textFieldStyle(.roundedBorder)
            SecureField(needsKey
                        ? L.text("API key (leave blank to keep existing Keychain key)",
                                 "API 密钥（留空保留钥匙串中已有密钥）")
                        : L.text("API key (optional, stored in Keychain)",
                                 "API 密钥（可选，存入钥匙串）"),
                        text: $apiKey)
                .textFieldStyle(.roundedBorder)
            Toggle(L.text("Requires API key", "需要 API 密钥"), isOn: $needsKey)
                .font(.caption)

            if let statusError {
                Text(statusError).font(.caption).foregroundStyle(Theme.critical)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Button(L.text("Close", "关闭")) { dismiss() }
                Spacer()
                if saving { ProgressView().controlSize(.small) }
                Button(L.text("Save server", "保存服务器")) { saveServer() }
                    .buttonStyle(.borderedProminent)
                    .disabled(saving
                              || name.trimmingCharacters(in: .whitespaces).isEmpty
                              || address.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(16)
        .frame(width: 440)
    }

    private func saveServer() {
        statusError = nil
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanAddr = address.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanModel = defaultModel.trimmingCharacters(in: .whitespacesAndNewlines)
        saving = true
        Task {
            defer { saving = false }
            do {
                try await chat.saveServer(name: cleanName, address: cleanAddr,
                                          key: cleanKey, app: app)
                if !cleanModel.isEmpty, let added = chat.providers.first(where: { $0.id == cleanName }) {
                    chat.select(added, preferredModel: cleanModel, app: app)
                    chat.persistCurrentSelection(app)
                }
                await chat.loadProviders(app)
                dismiss()
            } catch {
                statusError = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
            }
        }
    }

    private func removeServer(_ srv: String) {
        statusError = nil
        Task {
            do {
                await chat.removeServer(srv, app)
            } catch {
                statusError = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
            }
        }
    }
}

// MARK: - Conversation history popover (shared with the Qt dock)

struct AssistantHistoryPopover: View {
    @Environment(AppModel.self) private var app
    let chat: ChatModel
    let onRestore: () -> Void

    @State private var query = ""

    private var L: Language { app.language }

    private var filtered: [AssistantHistorySummary] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return chat.savedSessions }
        return chat.savedSessions.filter {
            $0.title.lowercased().contains(q)
                || $0.dataset.lowercased().contains(q)
                || $0.model.lowercased().contains(q)
        }
    }

    private func formattedDate(_ ts: Double) -> String {
        guard ts > 0 else { return "" }
        let d = Date(timeIntervalSince1970: ts)
        let f = DateFormatter()
        f.dateStyle = .short
        f.timeStyle = .short
        return f.string(from: d)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "clock.arrow.circlepath")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Conversation history", "历史对话记录"))
                    .font(.headline)
                Spacer()
                if chat.loadingHistory { ProgressView().controlSize(.mini) }
                Button { Task { await chat.loadSavedSessions(app) } } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .disabled(chat.loadingHistory)
                .helpAndLabel(L.text("Refresh history", "刷新历史记录"))
            }

            if chat.savedSessions.count > 4 {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.caption).foregroundStyle(Theme.mutedText)
                    TextField(L.text("Filter history…", "筛选历史对话…"), text: $query)
                        .textFieldStyle(.plain)
                        .font(.callout)
                    if !query.isEmpty {
                        Button { query = "" } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(Theme.mutedText)
                        }
                        .buttonStyle(.borderless)
                        .helpAndLabel(L.text("Clear filter", "清空筛选"))
                    }
                }
                .padding(.horizontal, 8).padding(.vertical, 5)
                .background(Theme.inset,
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            }

            Divider()

            if chat.savedSessions.isEmpty {
                Text(L.text("No saved conversations yet. Finished turns are archived automatically and shared with the Qt window.",
                            "暂无已保存的对话。完成的对话会自动归档并与 Qt 窗口共享。"))
                    .font(.callout).foregroundStyle(Theme.mutedText)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.vertical, 8)
            } else if filtered.isEmpty {
                Text(L.text("No conversations match \"\(query)\".",
                            "没有匹配“\(query)”的历史对话。"))
                    .font(.callout).foregroundStyle(Theme.mutedText)
                    .padding(.vertical, 6)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(filtered) { item in
                            historyRow(item)
                        }
                    }
                }
                .frame(maxHeight: 320)
            }
        }
        .padding(12)
        .frame(width: 370)
        .task { await chat.loadSavedSessions(app) }
    }

    private func historyRow(_ item: AssistantHistorySummary) -> some View {
        let isCurrent = item.id == chat.archiveID
        return HStack(spacing: 8) {
            Button {
                Task {
                    await chat.restoreSavedSession(id: item.id, app)
                    onRestore()
                }
            } label: {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 5) {
                        if isCurrent {
                            Circle().fill(Theme.accent).frame(width: 6, height: 6)
                        }
                        Text(item.title)
                            .font(.callout.weight(isCurrent ? .semibold : .regular))
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                    HStack(spacing: 6) {
                        let stamp = formattedDate(item.updatedAt)
                        if !stamp.isEmpty {
                            Text(stamp).font(.caption2).foregroundStyle(Theme.mutedText)
                        }
                        if !item.dataset.isEmpty {
                            Text(item.dataset)
                                .font(.caption2)
                                .foregroundStyle(Theme.mutedText)
                                .lineLimit(1).truncationMode(.middle)
                        }
                        if !item.model.isEmpty {
                            Text(item.model)
                                .font(.system(.caption2, design: .monospaced))
                                .foregroundStyle(Theme.mutedText.opacity(0.85))
                                .lineLimit(1).truncationMode(.middle)
                        }
                        Spacer(minLength: 0)
                        Text("\(item.messageCount) \(L.text("msgs", "条"))")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(Theme.mutedText)
                    }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(chat.sending)

            Button(role: .destructive) {
                Task { await chat.deleteSavedSession(id: item.id, app) }
            } label: {
                Image(systemName: "trash")
                    .font(.caption)
                    .foregroundStyle(Theme.mutedText)
            }
            .buttonStyle(.borderless)
            .helpAndLabel(L.text("Delete conversation", "删除此对话"))
        }
        .padding(.horizontal, 8).padding(.vertical, 6)
        .background(isCurrent ? Theme.accentWash.opacity(0.6) : Theme.inset.opacity(0.55),
                    in: RoundedRectangle(cornerRadius: 7, style: .continuous))
    }
}

// MARK: - Context & privacy inspector

struct AssistantContextPopover: View {
    @Environment(AppModel.self) private var app
    let chat: ChatModel

    private var L: Language { app.language }

    var body: some View {
        let activeRead = chat.resultsRead(app)
        let isLocal = chat.provider?.isLocal == true
        let consented = chat.hasDataConsent(app)

        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "shield.lefthalf.filled")
                    .foregroundStyle(Theme.accent)
                Text(L.text("Attached context & privacy", "当前上下文与隐私边界"))
                    .font(.headline)
                Spacer()
                Button { chat.syncContext(app) } label: {
                    Image(systemName: "arrow.triangle.2.circlepath")
                }
                .buttonStyle(.borderless)
                .disabled(chat.sending)
                .helpAndLabel(L.text("Sync context now", "立即同步上下文"))
            }

            Divider()

            VStack(alignment: .leading, spacing: 7) {
                contextRow(
                    label: L.text("Dataset", "数据集"),
                    value: app.table != nil ? datasetDetail
                        : L.text("No dataset open", "未打开数据集")
                )
                contextRow(
                    label: L.text("Active results", "当前结果"),
                    value: activeRead.map { ($0 as NSString).lastPathComponent }
                        ?? L.text("None", "无")
                )
                if let panel = app.panel {
                    contextRow(
                        label: L.text("Active panel", "当前面板"),
                        value: panel.title(app.language)
                    )
                }
                contextRow(
                    label: L.text("Target", "目标"),
                    value: app.target.isEmpty ? L.text("None", "无") : app.target
                )
            }

            Divider()

            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(L.text("Provider data consent", "模型数据授权"))
                        .font(.caption.weight(.semibold))
                    if isLocal {
                        Label(L.text("Local — nothing leaves this machine",
                                     "本地运行——数据不离开本机"),
                              systemImage: "lock.shield.fill")
                            .font(.caption)
                            .foregroundStyle(Theme.good)
                    } else if consented {
                        Label(L.text("Approved for this dataset",
                                     "当前数据集已授权"),
                              systemImage: "checkmark.circle.fill")
                            .font(.caption)
                            .foregroundStyle(Theme.good)
                    } else {
                        Text(L.text("Will ask before sending", "首次发送前将征求授权"))
                            .font(.caption)
                            .foregroundStyle(Theme.mutedText)
                    }
                }
                Spacer(minLength: 4)
                if !isLocal && consented {
                    Button(L.text("Revoke", "撤销"), role: .destructive) {
                        chat.revokeDataConsent(app)
                    }
                    .controlSize(.mini)
                }
            }

            Text(L.text(
                "Summary readings only — raw concentration and uncertainty matrices never leave this machine.",
                "仅发送工具摘要读数——原始浓度矩阵与不确定度矩阵绝不会离开本机。"))
                .font(.caption2)
                .foregroundStyle(Theme.mutedText)
                .fixedSize(horizontal: false, vertical: true)
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Theme.inset,
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        }
        .padding(12)
        .frame(width: 340)
    }

    private var datasetDetail: String {
        guard let table = app.table else { return "" }
        var bits = [(table.source as NSString).lastPathComponent]
        bits.append(L.text("\(table.rows) rows", "\(table.rows) 行"))
        bits.append(L.text("\(table.columns.count) columns", "\(table.columns.count) 列"))
        return bits.joined(separator: " · ")
    }

    private func contextRow(label: String, value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label)
                .font(.caption)
                .foregroundStyle(Theme.mutedText)
                .frame(width: 88, alignment: .leading)
            Text(value)
                .font(.caption)
                .lineLimit(2)
                .truncationMode(.middle)
            Spacer(minLength: 0)
        }
    }
}

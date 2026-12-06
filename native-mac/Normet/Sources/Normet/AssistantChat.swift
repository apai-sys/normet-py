import AppKit
import Observation
import SwiftUI

// MARK: - Assistant wire models

extension AssistantModel: Decodable {
    private enum CodingKeys: String, CodingKey { case name, label, detail, alive, efforts }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? name
        detail = try c.decodeIfPresent(String.self, forKey: .detail)
        alive = try c.decodeIfPresent(Bool.self, forKey: .alive)
        efforts = try c.decodeIfPresent([String].self, forKey: .efforts) ?? []
    }
}

/// An agent the analyst can talk to: a provider the engine ships (an API or a local
/// server), an hpc-agent forward, or a subscription command-line agent. Decodes both
/// the provider shape `assistant_providers` sends and the older one-shot payload.
extension AssistantProvider: Decodable {
    private enum CodingKeys: String, CodingKey {
        case id, label, kind, models, installed, address, hpc, custom
        case needsKey = "needs_key"
        case hasKey = "has_key"
        case keySet = "key_set"
        case keyEnv = "key_env"
        case savedAddress = "saved_address"
        case defaultModel = "default_model"
        case baseURL = "base_url"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decodeIfPresent(String.self, forKey: .id) ?? ""
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? id
        kind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "api"
        models = try c.decodeIfPresent([AssistantModel].self, forKey: .models) ?? []
        keySet = try c.decodeIfPresent(Bool.self, forKey: .keySet) ?? false
        installed = try c.decodeIfPresent(Bool.self, forKey: .installed) ?? true
        needsKey = try c.decodeIfPresent(Bool.self, forKey: .needsKey)
        hasKey = try c.decodeIfPresent(Bool.self, forKey: .hasKey)
        keyEnv = try c.decodeIfPresent(String.self, forKey: .keyEnv)
        custom = try c.decodeIfPresent(Bool.self, forKey: .custom)
        address = try c.decodeIfPresent(String.self, forKey: .address)
        savedAddress = try c.decodeIfPresent(String.self, forKey: .savedAddress)
        hpc = try c.decodeIfPresent(Bool.self, forKey: .hpc)
        defaultModel = try c.decodeIfPresent(String.self, forKey: .defaultModel)
        baseURL = try c.decodeIfPresent(String.self, forKey: .baseURL)
    }
}

/// `assistant_providers`: the API providers and local servers, the command-line
/// agents beside them, and the model spec the command line's environment selects.
/// The agents are marked and given a `cli:` id, as `assistant_start` names them.
struct AssistantProviderList: Decodable, Sendable {
    var providers: [AssistantProvider] = []
    var agents: [AssistantProvider] = []
    var selected: String = ""

    enum CodingKeys: String, CodingKey { case providers, agents, selected }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        providers = try c.decodeIfPresent([AssistantProvider].self, forKey: .providers) ?? []
        let rawAgents = try c.decodeIfPresent([AssistantProvider].self, forKey: .agents) ?? []
        agents = rawAgents.map { agent in
            AssistantProvider(
                id: "cli:" + agent.id, label: agent.label, kind: "cli",
                models: agent.models, keySet: true, installed: agent.installed)
        }
        selected = try c.decodeIfPresent(String.self, forKey: .selected) ?? ""
    }

    /// Everything the picker offers, the window's providers first.
    var merged: [AssistantProvider] { providers + agents }
}

/// `assistant_models`: what a provider serves at this moment. A server that does not
/// answer comes back with `ok` false and the reason in `error`, never as an RPC failure.
struct AssistantModelList: Decodable, Sendable {
    var provider: String = ""
    var kind: String? = nil
    var ok: Bool? = nil
    var error: String? = nil
    var baseURL: String? = nil
    var models: [AssistantModel] = []

    enum CodingKeys: String, CodingKey {
        case provider, kind, ok, error, models
        case baseURL = "base_url"
    }

    private enum LegacyKeys: String, CodingKey { case providerID = "provider_id" }

    init(provider: String, kind: String? = nil, ok: Bool? = nil, error: String? = nil,
         baseURL: String? = nil, models: [AssistantModel] = []) {
        self.provider = provider
        self.kind = kind
        self.ok = ok
        self.error = error
        self.baseURL = baseURL
        self.models = models
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let legacy = try decoder.container(keyedBy: LegacyKeys.self)
        provider = try c.decodeIfPresent(String.self, forKey: .provider)
            ?? legacy.decodeIfPresent(String.self, forKey: .providerID) ?? ""
        kind = try c.decodeIfPresent(String.self, forKey: .kind)
        ok = try c.decodeIfPresent(Bool.self, forKey: .ok)
        error = try c.decodeIfPresent(String.self, forKey: .error)
        baseURL = try c.decodeIfPresent(String.self, forKey: .baseURL)
        models = try c.decodeIfPresent([AssistantModel].self, forKey: .models) ?? []
    }
}

/// Persisted preferences in `~/.normet/assistant.json`; keys in the macOS Keychain,
/// whose `normet` service the Qt window also uses.
struct AssistantServerEntry: Decodable, Sendable, Equatable {
    var address: String
    var key: Bool = false
}

struct AssistantSettingsPayload: Decodable, Sendable {
    var modelSpec: String = ""
    var effort: String = "medium"
    var effortAPI: String = "auto"
    var typed: [String] = []
    var address: [String: String] = [:]
    var servers: [String: AssistantServerEntry] = [:]
    var textZoom: Double = 0
    var saveFolder: String = ""
    var hasKey: [String: Bool] = [:]

    enum CodingKeys: String, CodingKey {
        case effort, typed, address, servers
        case modelSpec = "model_spec"
        case effortAPI = "effort_api"
        case textZoom = "text_zoom"
        case saveFolder = "save_folder"
        case hasKey = "has_key"
    }

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelSpec = try c.decodeIfPresent(String.self, forKey: .modelSpec) ?? ""
        effort = try c.decodeIfPresent(String.self, forKey: .effort) ?? "medium"
        effortAPI = try c.decodeIfPresent(String.self, forKey: .effortAPI) ?? "auto"
        typed = try c.decodeIfPresent([String].self, forKey: .typed) ?? []
        address = try c.decodeIfPresent([String: String].self, forKey: .address) ?? [:]
        servers = try c.decodeIfPresent([String: AssistantServerEntry].self, forKey: .servers) ?? [:]
        textZoom = try c.decodeIfPresent(Double.self, forKey: .textZoom) ?? 0
        saveFolder = try c.decodeIfPresent(String.self, forKey: .saveFolder) ?? ""
        hasKey = try c.decodeIfPresent([String: Bool].self, forKey: .hasKey) ?? [:]
    }
}

private struct SessionStart: Decodable, Sendable {
    let sessionID: String
    enum CodingKeys: String, CodingKey { case sessionID = "session_id" }
}

/// One streamed event from a turn: assistant text, a tool call or its result, token
/// usage, a `<!-- next: ... -->` prompt suggestion, a run or result a tool left, a
/// recommended set-up, an open/save offer, the end of the turn, or a failure.
struct AssistantEvent: Decodable, Sendable {
    let type: String
    var id: String? = nil
    var text: String? = nil
    var name: String? = nil
    var args: String? = nil
    var error: Bool? = nil
    var input: Int? = nil
    var output: Int? = nil
    var results: String? = nil
    var kind: String? = nil
    var bundle: String? = nil
    var derivedFrom: String? = nil
    var example: String? = nil
    var data: String? = nil
    var factors: Int? = nil
    var target: String? = nil
    var predictors: [String]? = nil
    var confidence: String? = nil
    var reasons: String? = nil
    var changeIf: String? = nil
    var bend: Int? = nil
    var bendSummary: String? = nil
    var carriedOut: Bool? = nil
    var path: String? = nil
    var items: [String]? = nil
    var autoFolder: String? = nil

    enum CodingKeys: String, CodingKey {
        case id, type, text, name, args, error, input, output
        case results, kind, bundle, example, data
        case derivedFrom = "derived_from"
        case factors, target, predictors, confidence, reasons, bend
        case changeIf = "change_if"
        case bendSummary = "bend_summary"
        case carriedOut = "carried_out"
        case path, items
        case autoFolder = "auto_folder"
    }
}

/// One tool call in an assistant turn, with its compact arguments and expandable output.
struct AssistantStep: Identifiable, Equatable, Sendable {
    let id: String
    let name: String
    var args: String = ""
    var output: String = ""
    var isError = false
    var completed = false

    var callLine: String { args.isEmpty ? name : "\(name)(\(args))" }
}

/// A result a tool left that the app can show: a run archive the steps read, or a
/// result file the panels can open.
struct AssistantFit: Equatable, Sendable {
    let path: String
    let kind: String?
    var summary: String = ""
    var derivedFrom: String? = nil

    /// A run archive is what `train` or `normalise` wrote (`--run-path`).
    var isRunArchive: Bool {
        kind == "run" || (path as NSString).pathExtension.lowercased() == "joblib"
    }
}

/// A target and predictor set the assistant recommends: its reasons and confidence,
/// what would change the call, and whether full automatic already applied it.
struct AssistantProposal: Equatable, Sendable {
    let factors: Int
    let target: String
    let predictors: [String]
    let confidence: String
    let reasons: String
    let changeIf: String
    /// The open scan's bend, where the context supplies one; normet has no factor scan.
    let bend: Int?
    let bendSummary: String?
    let carriedOut: Bool
    var applied: Bool = false
    var appliedTarget: String? = nil
}

/// A file the assistant offers to open on screen: a saved session, a run archive, a
/// result table, or one the analyst named.
struct AssistantOpening: Equatable, Sendable {
    let path: String
    let reasons: String
    let carriedOut: Bool
    var applied: Bool = false
}

/// Files the assistant offers to save into a folder the analyst picks: the HTML report,
/// the result tables, the shell script, the session.
struct AssistantSave: Equatable, Sendable {
    let items: [String]
    let reasons: String
    let results: String
    var carriedOut: Bool = false
    var autoFolder: String = ""
    var applied: Bool = false
    var savedNote: String? = nil
    var savedFolder: String = ""
}

struct AssistantPoll: Decodable, Sendable {
    let events: [AssistantEvent]
    let active: Bool

    enum CodingKeys: String, CodingKey { case events, active }

    private enum LegacyKeys: String, CodingKey { case running }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let legacy = try decoder.container(keyedBy: LegacyKeys.self)
        events = try c.decodeIfPresent([AssistantEvent].self, forKey: .events) ?? []
        // The older one-shot turn used `running`; the contract uses `active`.
        active = try c.decodeIfPresent(Bool.self, forKey: .active)
            ?? legacy.decodeIfPresent(Bool.self, forKey: .running) ?? false
    }
}

extension JSONValue {
    /// Decode a bridge result into one of the assistant's wire models.
    func decoded<T: Decodable>(_ type: T.Type) throws -> T {
        let data = try JSONEncoder().encode(self)
        return try JSONDecoder().decode(type, from: data)
    }
}

/// Extraction and live-stream hiding of the model's `<!-- next: ... -->` line.
enum AssistantNextSuggestion {
    static func split(_ raw: String) -> (clean: String, next: String?) {
        guard !raw.isEmpty,
              let regex = try? NSRegularExpression(
                  pattern: #"\s*<!--\s*next:\s*(.*?)\s*-->\s*"#,
                  options: [.caseInsensitive, .dotMatchesLineSeparators]) else {
            return (raw, nil)
        }
        let ns = raw as NSString
        let full = NSRange(location: 0, length: ns.length)
        let matches = regex.matches(in: raw, range: full)
        guard let last = matches.last, last.numberOfRanges > 1 else {
            return (raw, nil)
        }
        let captured = ns.substring(with: last.range(at: 1))
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        let cleaned = regex.stringByReplacingMatches(in: raw, range: full, withTemplate: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (cleaned, captured.isEmpty ? nil : captured)
    }

    static func withoutPartial(_ live: String) -> String {
        let (clean, _) = split(live)
        if let openRange = clean.range(of: "<!--", options: .backwards),
           clean[openRange.lowerBound...].range(of: "-->") == nil {
            return String(clean[..<openRange.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return clean
    }
}

// MARK: - Chat model

/// The conversation, held by `AppModel` rather than the column's view, so closing the
/// column and opening it again keeps what was said and the agent's session.
@MainActor
@Observable
final class ChatModel {
    var providers: [AssistantProvider] = []
    var provider: AssistantProvider?
    var model: String = ""
    var effort: String = ""
    var apiKey: String = ""
    var baseURL: String = ""
    /// Full automatic: the turn's brief says the recommended set-up is applied and
    /// trained at once, and the chain walks the stages this record can reach.
    var auto = false
    /// The arbiter: where the context carries a scan's bend, a proposal that misses it
    /// says so on its card.
    var arbiter = false

    var messages: [ChatMessage] = []
    var sending = false
    var error: String?

    /// Live turn telemetry (activity label, start time for elapsed clock, cumulative tokens).
    var currentActivity: String = ""
    var turnStartedAt: Date?
    var usageIn: Int = 0
    var usageOut: Int = 0

    /// Next-prompt suggestion from the model's `<!-- next: ... -->` line.
    var modelSuggestion: String?

    /// Persisted preferences and 50-entry shell-style prompt history
    /// (`~/.normet/assistant.json`).
    var typedHistory: [String] = []
    private var typedIndex: Int?
    private var typedDraft: String = ""
    var textZoom: Double = 0
    var saveFolder: String = ""
    var savedAddresses: [String: String] = [:]
    var savedServers: [String: AssistantServerEntry] = [:]
    var hasKeyByProvider: [String: Bool] = [:]
    private var savedModelSpec: String = ""
    private var savedEffortCLI: String = "medium"
    private var savedEffortAPI: String = "auto"
    private var settingsLoaded = false

    /// Receipts of cards applied in the window since the last turn, sent with the next
    /// user message so the model knows what changed.
    var pendingNotes: [String] = []

    /// What the selected server serves now, and whether that read is in flight.
    var catalogue: AssistantModelList?
    var readingModels = false
    /// Whether the agents and their models are being read now.
    var readingProviders = false

    private var sessionID: String?
    private var pollTask: Task<Void, Never>?
    /// The newest result the assistant left, which its cards show as active.
    private(set) var ownRun: AssistantFit?

    /// The app the session was started on, kept so a reset can close it there.
    @ObservationIgnored private weak var lastApp: AppModel?

    /// What the model picker offers: a command-line agent's own list, or what the
    /// provider serves now -- a local server's catalogue, or a cluster's forwards.
    var modelChoices: [AssistantModel] {
        if provider?.isServer == true, let c = catalogue, !c.models.isEmpty {
            return c.models
        }
        return provider?.models ?? []
    }

    var efforts: [String] {
        modelChoices.first(where: { $0.name == model })?.efforts ?? []
    }

    var pickerEfforts: [String] {
        let raw = efforts
        guard !raw.isEmpty else { return [] }
        if provider?.isServer == true, !raw.contains("auto") {
            return ["auto"] + raw
        }
        return raw
    }

    func hasSavedKey(for providerID: String) -> Bool {
        if hasKeyByProvider[providerID] == true { return true }
        return providers.first(where: { $0.id == providerID })?.hasStoredKey == true
    }

    // MARK: - Prompt history & next-step suggestions

    /// Up / Down history navigation, shell style: Up walks back from the newest prompt,
    /// Down walks forward and restores the unsent draft past the newest entry.
    func historyStep(up: Bool, currentDraft: String) -> String? {
        guard !typedHistory.isEmpty else { return nil }
        if up {
            if let idx = typedIndex {
                if idx > 0 { typedIndex = idx - 1 }
            } else {
                typedDraft = currentDraft
                typedIndex = typedHistory.count - 1
            }
            return typedIndex.map { typedHistory[$0] }
        } else {
            guard let idx = typedIndex else { return nil }
            if idx < typedHistory.count - 1 {
                typedIndex = idx + 1
                return typedHistory[idx + 1]
            } else {
                typedIndex = nil
                return typedDraft
            }
        }
    }

    func recordTyped(_ prompt: String, _ app: AppModel?) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if typedHistory.last != trimmed {
            typedHistory.append(trimmed)
            if typedHistory.count > 50 {
                typedHistory.removeFirst(typedHistory.count - 50)
            }
        }
        typedIndex = nil
        typedDraft = ""
        if let app {
            saveSettings(app, ["typed_append": .string(trimmed)])
        }
    }

    func resetHistoryNavigation() {
        typedIndex = nil
        typedDraft = ""
    }

    /// Suggested next prompt for Tab completion: the model's own `<!-- next: ... -->`
    /// offer first, else a state-driven next step in the workflow.
    func suggestedPrompt(_ app: AppModel) -> String {
        if sending { return "" }
        if let next = modelSuggestion?.trimmingCharacters(in: .whitespacesAndNewlines),
           !next.isEmpty {
            return next
        }
        if app.table == nil {
            return app.language.text("What data do I need to train a model?",
                                     "训练模型需要哪些数据？")
        }
        if app.target.isEmpty {
            return app.language.text("Inspect the table and propose a target and predictors.",
                                     "查看表格并推荐目标与预测变量。")
        }
        if app.trained == nil {
            return app.language.text("Train the model with this set-up and read the fit.",
                                     "用这套设置训练模型并解读拟合结果。")
        }
        if app.normalisedPath == nil {
            return app.language.text("Normalise the record with this model and summarize it.",
                                     "用这个模型归一化整段记录并总结结果。")
        }
        return app.language.text("Decompose the emission signal and summarize the trend.",
                                 "分解排放信号并总结趋势。")
    }

    func zoomBy(_ step: Double, _ app: AppModel?) {
        let next = step == 0 ? 0.0 : max(-4.0, min(8.0, textZoom + step))
        guard next != textZoom else { return }
        textZoom = next
        if let app {
            saveSettings(app, ["text_zoom": .double(next)])
        }
    }

    func transcriptPlainText() -> String {
        messages.map(\.transcriptEntry).filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    // MARK: - Settings & providers

    func applySettingsPayload(_ s: AssistantSettingsPayload) {
        savedModelSpec = s.modelSpec
        savedEffortCLI = s.effort
        savedEffortAPI = s.effortAPI
        typedHistory = Array(s.typed.suffix(50))
        savedAddresses = s.address
        savedServers = s.servers
        textZoom = s.textZoom
        saveFolder = s.saveFolder
        hasKeyByProvider = s.hasKey
    }

    /// A saved session's provider choice, applied where the provider is already known
    /// and remembered for the next `loadProviders` where it is not.
    func adoptSessionChoice(providerID: String, model: String, baseURL: String) {
        guard !providerID.isEmpty else { return }
        savedModelSpec = model.isEmpty ? providerID : modelSpec(providerID, model)
        if !baseURL.isEmpty { savedAddresses[providerID] = baseURL }
        if let match = providers.first(where: { $0.id == providerID }) {
            select(match, preferredModel: model)
        }
    }

    private func modelSpec(_ providerID: String, _ model: String) -> String {
        if model.isEmpty { return providerID }
        if model.hasPrefix(providerID + ":") { return model }
        return providerID + ":" + model
    }

    func loadSettings(_ app: AppModel) async {
        do {
            let reply = try await rpc(app, "assistant_settings")
            applySettingsPayload(try reply.decoded(AssistantSettingsPayload.self))
            settingsLoaded = true
        } catch {
            // Older bridge or disconnected: keep defaults cleanly.
        }
    }

    func saveSettings(_ app: AppModel, _ params: [String: JSONValue]) {
        Task {
            if let reply = try? await rpc(app, "assistant_save_settings", params),
               let updated = try? reply.decoded(AssistantSettingsPayload.self) {
                applySettingsPayload(updated)
            }
        }
    }

    func persistCurrentSelection(_ app: AppModel) {
        guard let p = provider else { return }
        let spec = modelSpec(p.id, model)
        savedModelSpec = spec
        var payload: [String: JSONValue] = ["model_spec": .string(spec)]
        if !effort.isEmpty {
            if p.isCLI {
                savedEffortCLI = effort
                payload["effort"] = .string(effort)
            } else {
                savedEffortAPI = effort
                payload["effort_api"] = .string(effort)
            }
        }
        saveSettings(app, payload)
    }

    func persistProviderConnection(_ app: AppModel) {
        guard let p = provider, p.isServer else { return }
        var payload: [String: JSONValue] = ["provider": .string(p.id)]
        if !p.isForwarded {
            payload["base_url"] = .string(baseURL)
        }
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedKey.isEmpty {
            payload["api_key"] = .string(trimmedKey)
        }
        saveSettings(app, payload)
    }

    /// Add or change a custom OpenAI-compatible server: saved beside the command
    /// line's own settings, its key stored in the Keychain by the bridge.
    func saveServer(name: String, address: String, key: String, app: AppModel) async throws {
        var params: [String: JSONValue] = [
            "server_name": .string(name),
            "server_address": .string(address),
            "server_needs_key": .bool(!key.isEmpty),
        ]
        if !key.isEmpty { params["api_key"] = .string(key) }
        let reply = try await rpc(app, "assistant_save_settings", params)
        applySettingsPayload(try reply.decoded(AssistantSettingsPayload.self))
        await loadProviders(app)
        if let added = providers.first(where: { $0.id == name }) {
            select(added)
            persistCurrentSelection(app)
        }
    }

    func removeServer(_ name: String, _ app: AppModel) async {
        guard let reply = try? await rpc(
            app, "assistant_save_settings", ["drop_server": .string(name)]),
              let updated = try? reply.decoded(AssistantSettingsPayload.self) else { return }
        applySettingsPayload(updated)
        await loadProviders(app)
    }

    /// Read the agents and their models, restoring the analyst's last provider/model/
    /// effort from `~/.normet/assistant.json` on first open.
    func loadProviders(_ app: AppModel, fresh: Bool = false) async {
        readingProviders = true
        defer { readingProviders = false }
        if !settingsLoaded {
            await loadSettings(app)
        }
        do {
            var params: [String: JSONValue] = [:]
            if fresh { params["fresh"] = .bool(true) }
            let reply = try await rpc(app, "assistant_providers", params)
            let list = try reply.decoded(AssistantProviderList.self)
            providers = list.merged
            guard !providers.isEmpty else { return }
            guard let chosen = provider else {
                if !sending {
                    restoreInitialProvider(selected: list.selected)
                }
                return
            }
            guard let updated = providers.first(where: { $0.id == chosen.id }) else {
                if !sending { select(providers.first) }
                return
            }
            provider = updated
            let validModels = updated.isServer ? modelChoices.map(\.name)
                : updated.models.map(\.name)
            if !sending, !validModels.isEmpty, !validModels.contains(model) {
                model = validModels.first ?? ""
                onModelChange()
            }
        } catch { self.error = msg(error) }
    }

    private func restoreInitialProvider(selected: String) {
        let spec = savedModelSpec.isEmpty ? selected : savedModelSpec
        if !spec.isEmpty, let (match, wanted) = matchingProvider(spec) {
            select(match, preferredModel: wanted)
            return
        }
        // What can answer now, best first: a cluster with a live forward, a local
        // server with models, an installed agent, a provider whose key is set, then any.
        let ranked = providers.sorted { lhs, rhs in
            func score(_ provider: AssistantProvider) -> Int {
                switch provider.kind {
                case "hpc": return provider.models.isEmpty ? 4 : 6
                case "local": return provider.models.isEmpty ? 2 : 5
                case "cli": return provider.installed ? 3 : 0
                default: return provider.hasStoredKey ? 3 : 1
                }
            }
            return score(lhs) > score(rhs)
        }
        select(ranked.first ?? providers.first)
    }

    /// A saved model spec names a provider and a model; a CLI provider's id carries a
    /// colon of its own ("cli:claude-code"), so match the longest known id prefix
    /// rather than splitting on the first colon.
    private func matchingProvider(_ spec: String) -> (AssistantProvider, String)? {
        let matches = providers.filter { spec == $0.id || spec.hasPrefix($0.id + ":") }
        guard let match = matches.max(by: { $0.id.count < $1.id.count }) else { return nil }
        let prefix = match.id + ":"
        let wanted = spec.hasPrefix(prefix) ? String(spec.dropFirst(prefix.count)) : ""
        return (match, wanted)
    }

    /// A model as the provider names it: a full name, a short one, or a saved spec's rest.
    private func resolvedModel(_ preferred: String, in p: AssistantProvider) -> String {
        guard !preferred.isEmpty else { return p.defaultModelName }
        let names = p.models.map(\.name)
        if names.contains(preferred) { return preferred }
        let full = p.id + ":" + preferred
        if names.contains(full) { return full }
        if let suffix = names.first(where: { $0.hasSuffix(":" + preferred) }) { return suffix }
        return preferred
    }

    func select(_ p: AssistantProvider?, preferredModel: String = "") {
        provider = p
        catalogue = nil
        apiKey = ""
        if let p {
            baseURL = savedAddresses[p.id] ?? p.savedAddress ?? p.address ?? p.baseURL ?? ""
            model = resolvedModel(preferredModel, in: p)
            effort = preferredEffort(for: p, choices: pickerEfforts)
        } else {
            baseURL = ""
            model = ""
            effort = ""
        }
        resetSession()
    }

    private func preferredEffort(for provider: AssistantProvider, choices: [String]) -> String {
        guard !choices.isEmpty else { return "" }
        let wanted = provider.isCLI ? savedEffortCLI : savedEffortAPI
        if choices.contains(wanted) { return wanted }
        return choices.first ?? ""
    }

    /// Read what the provider serves now and choose a model if none is chosen or the
    /// chosen one is gone (preserving a restored model when it is still offered).
    func loadModels(_ app: AppModel) async {
        guard let p = provider, p.isServer else { catalogue = nil; return }
        readingModels = true
        defer { readingModels = false }
        var params: [String: JSONValue] = ["provider": .string(p.id)]
        if !baseURL.isEmpty { params["base_url"] = .string(baseURL) }
        if !apiKey.isEmpty { params["api_key"] = .string(apiKey) }
        do {
            let reply = try await rpc(app, "assistant_models", params)
            var list = try reply.decoded(AssistantModelList.self)
            if list.ok == nil { list.ok = (list.error ?? "").isEmpty }
            if list.provider.isEmpty { list.provider = p.id }
            catalogue = list
            if !sending, list.ok == true {
                if !list.models.contains(where: { $0.name == model }) {
                    if let first = list.models.first(where: { $0.alive != false })
                        ?? list.models.first {
                        model = first.name
                        onModelChange()
                    }
                } else if effort.isEmpty || !pickerEfforts.contains(effort) {
                    effort = preferredEffort(for: p, choices: pickerEfforts)
                }
            }
        } catch {
            catalogue = AssistantModelList(
                provider: p.id, kind: p.isForwarded ? "hpc" : "server", ok: false,
                error: msg(error), models: [])
        }
    }

    func onModelChange() {
        effort = provider.map { preferredEffort(for: $0, choices: pickerEfforts) } ?? ""
        resetSession()
    }

    /// Ends the conversation's bridge-side session -- its CLI agent's process or API
    /// client -- where one was started, and forgets it: the next message starts a new one.
    func resetSession() {
        let wasSending = sending
        pollTask?.cancel()
        pollTask = nil
        sending = false
        currentActivity = ""
        turnStartedAt = nil
        if let id = sessionID {
            Task { [weak self] in
                guard let app = self?.lastApp else { return }
                _ = try? await app.client?.call("assistant_close", ["session_id": .string(id)])
            }
        }
        sessionID = nil
        ownRun = nil
        if wasSending, let last = messages.indices.last,
           messages[last].role == .assistant, messages[last].text.isEmpty {
            messages[last].interrupted = true
        }
    }

    /// Drop the bridge session without an RPC (the engine is being disconnected).
    func detach() {
        pollTask?.cancel()
        pollTask = nil
        sending = false
        currentActivity = ""
        turnStartedAt = nil
        sessionID = nil
        ownRun = nil
    }

    func newChat() {
        resetSession()
        messages = []
        error = nil
        modelSuggestion = nil
        pendingNotes = []
        usageIn = 0
        usageOut = 0
        ownRun = nil
        resetHistoryNavigation()
    }

    func stop(_ app: AppModel) {
        guard let id = sessionID else { return }
        currentActivity = app.language.text("Stopping…", "正在停止…")
        Task { _ = try? await rpc(app, "assistant_cancel", ["session_id": .string(id)]) }
    }

    func setMode(_ app: AppModel) {
        guard let id = sessionID else { return }
        Task {
            _ = try? await rpc(app, "assistant_set_mode", [
                "session_id": .string(id),
                "auto": .bool(auto),
                "arbiter": .bool(arbiter),
            ])
        }
    }

    // MARK: - Context chip

    /// The window as the chip shows it and the model is told: the table, the target
    /// and the run archive the steps read.
    func contextLabel(_ app: AppModel) -> String {
        var parts: [String] = []
        if let table = app.table {
            let name = (table.source as NSString).lastPathComponent
            parts.append(app.language.text("Table: ", "表格：") + name)
        } else {
            parts.append(app.language.text("Table: none", "表格：无"))
        }
        parts.append(
            app.language.text("target: ", "目标：")
                + (app.target.isEmpty ? app.language.text("none", "无") : app.target))
        if let run = app.runArchive {
            parts.append(
                app.language.text("run: ", "运行：") + (run as NSString).lastPathComponent)
        }
        return parts.joined(separator: " · ")
    }

    private func context(_ app: AppModel) -> JSONValue {
        var table: [String: JSONValue] = [:]
        if let summary = app.table {
            table["name"] = .string((summary.source as NSString).lastPathComponent)
            table["path"] = .string(app.tablePath ?? summary.source)
            table["rows"] = .int(summary.rows)
            table["columns"] = .array(summary.columns.map { .string($0) })
        }
        var ctx: [String: JSONValue] = [
            "table": .object(table),
            "target": .string(app.target),
            "predictors": .array(app.predictorList.map { .string($0) }),
            "backend": .string(app.backend),
            "ui_lang": .string(app.language.rawValue),
        ]
        if let path = app.tablePath { ctx["data"] = .string(path) }
        if let run = app.runArchive { ctx["run"] = .string(run) }
        if let result = app.normalisedPath { ctx["results"] = .string(result) }
        return .object(ctx)
    }

    // MARK: - Card actions & receipts

    /// Apply a recommended set-up: the target and the predictor ticks. An analyst's
    /// Apply trains at once; full automatic's card leaves the fit to the chain's own
    /// `train` step, so the same set-up is never fitted twice.
    func applyProposal(messageID: UUID, index: Int, _ app: AppModel, train: Bool = true) {
        guard let mIdx = messages.firstIndex(where: { $0.id == messageID }),
              messages[mIdx].proposals.indices.contains(index) else { return }
        let proposal = messages[mIdx].proposals[index]
        messages[mIdx].proposals[index].applied = true
        messages[mIdx].proposals[index].appliedTarget = proposal.target
        let target = proposal.target.isEmpty ? app.target : proposal.target
        if !target.isEmpty { app.target = target }
        let calendar = Set(AppModel.calendarVariables)
        let wanted = Set(proposal.predictors).subtracting([target])
        app.covariates = wanted.subtracting(calendar)
        let calendarPicks = wanted.intersection(calendar)
        if !calendarPicks.isEmpty { app.timeVariables = calendarPicks }
        app.panel = .model
        let actor = proposal.carriedOut ? "carried out" : "applied"
        if train {
            Task { await app.runTrain() }
            pendingNotes.append(
                app.language.text(
                    "[The set-up was \(actor): target \(target); predictors "
                        + proposal.predictors.joined(separator: ", ") + "; training started.]",
                    "[已\(proposal.carriedOut ? "自动" : "")应用建模设置：目标 \(target)；预测变量 "
                        + proposal.predictors.joined(separator: "、") + "；训练已开始。]"))
        } else {
            pendingNotes.append(
                app.language.text(
                    "[The set-up was \(actor): target \(target); predictors "
                        + proposal.predictors.joined(separator: ", ")
                        + "; the chain's train step fits it.]",
                    "[已\(proposal.carriedOut ? "自动" : "")应用建模设置：目标 \(target)；预测变量 "
                        + proposal.predictors.joined(separator: "、") + "；由流程的训练步骤拟合。]"))
        }
    }

    func applyOpening(messageID: UUID, index: Int, path: String, _ app: AppModel) {
        if let mIdx = messages.firstIndex(where: { $0.id == messageID }),
           messages[mIdx].openings.indices.contains(index) {
            messages[mIdx].openings[index].applied = true
        }
        let short = (path as NSString).lastPathComponent
        let opens = Self.openableExtensions.contains(
            (path as NSString).pathExtension.lowercased())
        pendingNotes.append(opens
            ? app.language.text(
                "[The analyst opened \(short) on screen.]",
                "[分析者在窗口中打开了 \(short)。]")
            : app.language.text(
                "[The analyst revealed \(short) in Finder.]",
                "[分析者在访达中显示了 \(short)。]"))
        openFile(path, app)
    }

    /// The extensions the window itself opens; anything else is revealed in Finder
    /// (a Qt `.normet` bundle needs the Qt window's File -> Load Results).
    static let openableExtensions: Set<String> = [
        "json", "joblib", "csv", "tsv", "xlsx", "xls", "parquet", "feather",
    ]

    /// Open a file the assistant named: a session goes through the app's restore path,
    /// a run archive becomes the archive the run-archive steps read, a result table is
    /// read by the series panels, and a data table is opened as one.
    func openFile(_ path: String, _ app: AppModel) {
        guard FileManager.default.fileExists(atPath: path) else {
            self.error = app.language.text("File not found: \(path)", "文件不存在：\(path)")
            return
        }
        switch (path as NSString).pathExtension.lowercased() {
        case "json":
            Task { await app.loadSession(from: path) }
        case "joblib":
            app.chooseRun(path)
            app.panel = .pdp
        case "csv", "tsv":
            Task { await app.readResult(path) }
            app.panel = .normalise
        case "xlsx", "xls", "parquet", "feather":
            Task { await app.load(path: path) }
            app.panel = .data
        case "normet":
            revealInFinder(path)
        default:
            revealInFinder(path)
        }
    }

    func recordSaveReceipt(messageID: UUID, index: Int, folder: String,
                           writtenCount: Int, note: String, automatic: Bool = false,
                           app: AppModel) {
        if let mIdx = messages.firstIndex(where: { $0.id == messageID }),
           messages[mIdx].saves.indices.contains(index) {
            messages[mIdx].saves[index].applied = true
            messages[mIdx].saves[index].savedNote = note
            messages[mIdx].saves[index].savedFolder = folder
        }
        let actorEN = automatic ? "Automatically" : "The analyst"
        let actorZH = automatic ? "已自动" : "分析者"
        pendingNotes.append(app.language.text(
            "[\(actorEN) saved \(writtenCount) file(s) into \(folder).]",
            "[\(actorZH)保存了 \(writtenCount) 个文件到 \(folder)。]"))
    }

    /// Make a run archive the one the run-archive steps read, or a result file the
    /// one the series panels show.
    func makeFitActive(_ fit: AssistantFit, _ app: AppModel) {
        ownRun = fit
        let short = (fit.path as NSString).lastPathComponent
        if fit.isRunArchive {
            app.chooseRun(fit.path)
            app.panel = .pdp
            pendingNotes.append(app.language.text(
                "[The analyst made \(short) the run archive the steps read.]",
                "[分析者已将 \(short) 设为各步骤读取的运行档案。]"))
        } else {
            openFile(fit.path, app)
            pendingNotes.append(app.language.text(
                "[The analyst showed \(short) on screen.]",
                "[分析者在窗口中显示了 \(short)。]"))
        }
    }

    func take(_ fit: AssistantFit, _ app: AppModel) {
        ownRun = fit
        if auto, fit.isRunArchive, !fit.path.isEmpty {
            app.chooseRun(fit.path)
        }
    }

    func isActive(_ fit: AssistantFit, _ app: AppModel) -> Bool {
        if fit.isRunArchive {
            return fit.path == app.runArchive
                || (app.runArchive == nil && fit.path == app.latestRun)
        }
        if fit.path == app.tablePath { return true }
        if fit.path == app.normalisedPath { return true }
        return false
    }

    func updateSaveFolder(_ folder: String, _ app: AppModel) {
        let clean = folder.trimmingCharacters(in: .whitespacesAndNewlines)
        saveFolder = clean
        saveSettings(app, ["save_folder": .string(clean)])
    }

    // MARK: - Session & streaming turn

    private func rpc(_ app: AppModel, _ method: String,
                     _ params: [String: JSONValue] = [:]) async throws -> JSONValue {
        guard let client = app.client else { throw BridgeError.notStarted }
        return try await client.call(method, params)
    }

    private func ensureSession(_ app: AppModel) async throws -> String {
        lastApp = app
        if let id = sessionID { return id }
        guard let p = provider else { throw BridgeError.failed("no provider selected") }
        persistCurrentSelection(app)
        persistProviderConnection(app)
        var params: [String: JSONValue] = [
            "provider": .string(p.id),
            "model": .string(model),
            "effort": .string(effort),
            "context": context(app),
            "auto": .bool(auto),
            "arbiter": .bool(arbiter),
        ]
        if p.isServer {
            if !apiKey.isEmpty { params["api_key"] = .string(apiKey) }
            if !baseURL.isEmpty { params["base_url"] = .string(baseURL) }
        }
        let reply = try await rpc(app, "assistant_start", params)
        let started = try reply.decoded(SessionStart.self)
        if Task.isCancelled {
            Task {
                _ = try? await app.client?.call(
                    "assistant_close", ["session_id": .string(started.sessionID)])
            }
            throw CancellationError()
        }
        sessionID = started.sessionID
        return started.sessionID
    }

    func send(_ app: AppModel, _ text: String, typed: Bool = true) {
        let prompt = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !sending else { return }
        error = nil
        modelSuggestion = nil
        if typed {
            recordTyped(prompt, app)
        }
        messages.append(ChatMessage(role: .user, text: prompt))
        messages.append(ChatMessage(role: .assistant))
        let notesToSend = pendingNotes
        pendingNotes = []
        sending = true
        turnStartedAt = Date()
        currentActivity = app.language.text("Thinking…", "思考中…")
        pollTask = Task { await self.run(app, prompt, notes: notesToSend) }
    }

    private func run(_ app: AppModel, _ prompt: String, notes: [String]) async {
        do {
            let id = try await ensureSession(app)
            var sendParams: [String: JSONValue] = [
                "session_id": .string(id),
                "text": .string(prompt),
                "context": context(app),
            ]
            if !notes.isEmpty {
                sendParams["notes"] = .array(notes.map { .string($0) })
            }
            _ = try await rpc(app, "assistant_send", sendParams)
            while !Task.isCancelled {
                try await Task.sleep(nanoseconds: 350_000_000)
                let reply = try await rpc(app, "assistant_poll",
                                          ["session_id": .string(id)])
                let poll = try reply.decoded(AssistantPoll.self)
                apply(poll.events, app)
                if !poll.active { break }
            }
        } catch {
            if !Task.isCancelled { self.error = msg(error) }
        }
        if !Task.isCancelled {
            settleLastReply()
            sending = false
            currentActivity = ""
            turnStartedAt = nil
        }
    }

    private func settleLastReply() {
        guard let last = messages.indices.last, messages[last].role == .assistant else { return }
        let (clean, next) = AssistantNextSuggestion.split(messages[last].rawText)
        messages[last].text = clean
        if let next { modelSuggestion = next }
        for i in messages[last].stepItems.indices where !messages[last].stepItems[i].completed {
            messages[last].stepItems[i].completed = true
        }
    }

    private func msg(_ error: Error) -> String {
        (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
    }

    func apply(_ events: [AssistantEvent], _ app: AppModel) {
        guard !messages.isEmpty else { return }
        let last = messages.count - 1
        let msgID = messages[last].id
        for e in events {
            switch e.type {
            case "text":
                let chunk = e.text ?? ""
                messages[last].rawText += chunk
                messages[last].text = AssistantNextSuggestion.withoutPartial(messages[last].rawText)
                currentActivity = app.language.text("Writing…", "生成回答中…")
            case "step":
                if let n = e.name {
                    messages[last].steps.append(n)
                    let stepID = e.id ?? UUID().uuidString
                    messages[last].stepItems.append(
                        AssistantStep(id: stepID, name: n, args: e.args ?? ""))
                    currentActivity = "\(n)…"
                }
            case "tool_result":
                let idx = messages[last].stepItems.firstIndex { step in
                    if let eid = e.id, !eid.isEmpty { return step.id == eid }
                    return !step.completed && step.name == (e.name ?? "")
                }
                if let idx {
                    messages[last].stepItems[idx].output = e.text ?? ""
                    messages[last].stepItems[idx].isError = (e.error == true)
                    messages[last].stepItems[idx].completed = true
                }
                currentActivity = app.language.text("Thinking…", "思考中…")
            case "note":
                if let t = e.text?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty {
                    messages[last].notes.append(t)
                    currentActivity = t
                }
            case "usage":
                usageIn += e.input ?? 0
                usageOut += e.output ?? 0
            case "suggestion":
                if let t = e.text, !t.isEmpty {
                    modelSuggestion = t
                }
            case "results":
                if let path = e.results ?? e.bundle, !path.isEmpty {
                    let fit = AssistantFit(path: path, kind: e.kind, summary: path,
                                            derivedFrom: e.derivedFrom)
                    take(fit, app)
                    messages[last].fits.append(fit)
                }
            case "proposal":
                let target = e.target ?? ""
                let predictors = e.predictors ?? []
                let factors = e.factors ?? predictors.count
                let proposal = AssistantProposal(
                    factors: factors,
                    target: target,
                    predictors: predictors,
                    confidence: e.confidence ?? "",
                    reasons: e.reasons ?? "",
                    changeIf: e.changeIf ?? "",
                    bend: e.bend,
                    bendSummary: e.bendSummary,
                    carriedOut: e.carriedOut == true)
                let proposalIndex = messages[last].proposals.count
                messages[last].proposals.append(proposal)
                // Normet's recommendation is a set-up; full automatic ticks it at
                // once, and the chain's train step makes the one fit.
                if proposal.carriedOut {
                    applyProposal(messageID: msgID, index: proposalIndex, app, train: false)
                }
            case "open":
                if let path = e.path, !path.isEmpty {
                    let opening = AssistantOpening(path: path,
                                                   reasons: e.reasons ?? "",
                                                   carriedOut: e.carriedOut == true)
                    messages[last].openings.append(opening)
                    if opening.carriedOut {
                        openFile(path, app)
                    }
                }
            case "save":
                if let items = e.items, !items.isEmpty {
                    let carried = e.carriedOut == true
                    let autoFolder = e.autoFolder ?? ""
                    let saveItem = AssistantSave(
                        items: items, reasons: e.reasons ?? "", results: e.results ?? "",
                        carriedOut: carried, autoFolder: autoFolder)
                    let saveIdx = messages[last].saves.count
                    messages[last].saves.append(saveItem)
                    if carried, !autoFolder.isEmpty {
                        Task {
                            await performAutoSave(
                                messageID: msgID, index: saveIdx,
                                save: saveItem, folder: autoFolder, app: app)
                        }
                    }
                }
            case "error":
                messages[last].failed = true
                let errLine = e.text ?? "error"
                messages[last].rawText += (messages[last].rawText.isEmpty ? "" : "\n") + errLine
                messages[last].text = AssistantNextSuggestion.withoutPartial(messages[last].rawText)
            case "done":
                settleLastReply()
            default: break
            }
        }
    }

    private func performAutoSave(messageID: UUID, index: Int, save: AssistantSave,
                                 folder: String, app: AppModel) async {
        do {
            let written = try await saveItems(save, folder: folder, app: app)
            let names = written.map { ($0 as NSString).lastPathComponent }
            let note = names.isEmpty
                ? app.language.text("Saved to \(folder).", "已保存到 \(folder)。")
                : app.language.text("Saved to \(folder): " + names.joined(separator: ", ") + ".",
                                    "已保存到 \(folder)：" + names.joined(separator: "、") + "。")
            recordSaveReceipt(messageID: messageID, index: index, folder: folder,
                              writtenCount: written.count, note: note, automatic: true,
                              app: app)
        } catch {
            if let mIdx = messages.firstIndex(where: { $0.id == messageID }),
               messages[mIdx].saves.indices.contains(index) {
                messages[mIdx].saves[index].savedNote = msg(error)
            }
        }
    }

    /// Carry out a save card with the bridge's own writers: the HTML report, the result
    /// tables, the shell script and the session, as the window's save menu writes them.
    func saveItems(_ save: AssistantSave, folder: String, app: AppModel) async throws -> [String] {
        try FileManager.default.createDirectory(
            atPath: folder, withIntermediateDirectories: true)
        let reply = try await rpc(app, "assistant_save_items", [
            "folder": .string(folder),
            "items": .array(save.items.map { .string($0) }),
            "data_path": .string(app.tablePath ?? ""),
            "results_path": .string(save.results),
            // The report's headings and figure texts follow the window's language.
            "lang": .string(app.language.rawValue),
        ])
        return (reply["written"]?.arrayValue ?? []).compactMap(\.stringValue)
    }
}

// MARK: - AppKit composer (Tab completion, Up/Down history, Shift+Return newline)

private final class ComposerNSTextView: NSTextView {
    var placeholderText: String = "" {
        didSet { if placeholderText != oldValue { needsDisplay = true } }
    }
    var isSuggestionPlaceholder: Bool = false {
        didSet { if isSuggestionPlaceholder != oldValue { needsDisplay = true } }
    }
    var onFocusChange: ((Bool) -> Void)?

    override func becomeFirstResponder() -> Bool {
        let ok = super.becomeFirstResponder()
        if ok { onFocusChange?(true) }
        return ok
    }

    override func resignFirstResponder() -> Bool {
        let ok = super.resignFirstResponder()
        if ok { onFocusChange?(false) }
        return ok
    }

    override func didChangeText() {
        super.didChangeText()
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard string.isEmpty, !placeholderText.isEmpty else { return }
        let f = font ?? AssistantTypography.bodyNSFont(size: NSFont.systemFontSize)
        let style = NSMutableParagraphStyle()
        style.lineBreakMode = .byWordWrapping
        style.lineSpacing = 1.5
        let inset = textContainerInset
        let pad = textContainer?.lineFragmentPadding ?? 5
        let rect = NSRect(
            x: inset.width + pad,
            y: inset.height,
            width: max(20, bounds.width - 2 * (inset.width + pad)),
            height: max(16, bounds.height - 2 * inset.height)
        )
        let attr = NSMutableAttributedString()
        if isSuggestionPlaceholder {
            attr.append(NSAttributedString(string: "⇥ ", attributes: [
                .font: f,
                .foregroundColor: NSColor.tertiaryLabelColor,
                .paragraphStyle: style,
            ]))
        }
        attr.append(NSAttributedString(string: placeholderText, attributes: [
            .font: f,
            .foregroundColor: NSColor.secondaryLabelColor.withAlphaComponent(0.68),
            .paragraphStyle: style,
        ]))
        attr.draw(with: rect, options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine])
    }
}

struct AssistantComposerInput: NSViewRepresentable {
    @Binding var text: String
    let placeholder: String
    let suggestion: String
    let fontSize: CGFloat
    let focusTrigger: Int
    let onFocusChange: (Bool) -> Void
    let onHistory: (Bool) -> String?
    let onTypedEdit: () -> Void
    let onSubmit: () -> Void

    private static let insetX: CGFloat = 4
    private static let insetY: CGFloat = 6
    private static let linePad: CGFloat = 5

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView(frame: NSRect(x: 0, y: 0, width: 280, height: 36))
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.scrollerStyle = .overlay
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = false
        scroll.autohidesScrollers = true

        let tv = ComposerNSTextView(frame: scroll.contentView.bounds)
        tv.isRichText = false
        tv.importsGraphics = false
        tv.allowsUndo = true
        tv.isAutomaticQuoteSubstitutionEnabled = false
        tv.isAutomaticDashSubstitutionEnabled = false
        tv.drawsBackground = false
        tv.textColor = .labelColor
        tv.insertionPointColor = .controlAccentColor
        tv.textContainerInset = NSSize(width: Self.insetX, height: Self.insetY)
        tv.minSize = NSSize(width: 0, height: 0)
        tv.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude,
                            height: CGFloat.greatestFiniteMagnitude)
        tv.isVerticallyResizable = true
        tv.isHorizontallyResizable = false
        tv.autoresizingMask = [.width]
        tv.textContainer?.lineFragmentPadding = Self.linePad
        tv.textContainer?.widthTracksTextView = true
        tv.textContainer?.containerSize = NSSize(
            width: scroll.contentView.bounds.width,
            height: CGFloat.greatestFiniteMagnitude)
        tv.delegate = context.coordinator
        tv.onFocusChange = { focused in
            DispatchQueue.main.async {
                context.coordinator.parent.onFocusChange(focused)
            }
        }

        scroll.documentView = tv
        context.coordinator.textView = tv
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        context.coordinator.parent = self
        guard let tv = context.coordinator.textView else { return }
        if tv.string != text {
            context.coordinator.programmaticChange = true
            tv.string = text
            let end = (text as NSString).length
            tv.setSelectedRange(NSRange(location: end, length: 0))
            context.coordinator.programmaticChange = false
        }
        let targetFont = AssistantTypography.bodyNSFont(size: fontSize)
        if tv.font != targetFont {
            tv.font = targetFont
        }
        let activeSuggestion = suggestion.trimmingCharacters(in: .whitespacesAndNewlines)
        tv.isSuggestionPlaceholder = !activeSuggestion.isEmpty
        tv.placeholderText = activeSuggestion.isEmpty ? placeholder : activeSuggestion

        if context.coordinator.lastFocusTrigger != focusTrigger {
            context.coordinator.lastFocusTrigger = focusTrigger
            DispatchQueue.main.async {
                tv.window?.makeFirstResponder(tv)
            }
        }
    }

    /// Pure, side-effect-free height measurement from `(text, placeholder, fontSize, width)`.
    /// Mutating AppKit containers or SwiftUI `@State` during `sizeThatFits` creates a
    /// 60 fps layout oscillation loop whenever text wraps near a line boundary.
    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSScrollView,
                      context: Context) -> CGSize? {
        let width = max(80, proposal.width ?? 280)
        let activeSuggestion = suggestion.trimmingCharacters(in: .whitespacesAndNewlines)
        let isSug = !activeSuggestion.isEmpty
        let shownPlaceholder = isSug ? activeSuggestion : placeholder
        let h = Self.pureHeight(
            text: text,
            placeholder: shownPlaceholder,
            isSuggestion: isSug,
            fontSize: fontSize,
            width: width
        )
        return CGSize(width: width, height: h)
    }

    static func pureHeight(text: String, placeholder: String, isSuggestion: Bool,
                           fontSize: CGFloat, width: CGFloat) -> CGFloat {
        let font = AssistantTypography.bodyNSFont(size: fontSize)
        let lineH = ceil(font.ascender - font.descender + font.leading) + 3
        let insetH = insetY * 2 + 4
        let minH = lineH + insetH
        let maxH = lineH * 6 + insetH
        let textW = max(40, width - 2 * (insetX + linePad))

        let measuredH: CGFloat
        if text.isEmpty {
            if placeholder.isEmpty {
                measuredH = lineH
            } else {
                let prefix = isSuggestion ? "⇥ " : ""
                let style = NSMutableParagraphStyle()
                style.lineBreakMode = .byWordWrapping
                style.lineSpacing = 1.5
                let rect = ((prefix + placeholder) as NSString).boundingRect(
                    with: NSSize(width: textW, height: lineH * 2 + 6),
                    options: [.usesLineFragmentOrigin],
                    attributes: [.font: font, .paragraphStyle: style]
                )
                measuredH = min(lineH * 2 + 4, max(lineH, ceil(rect.height)))
            }
        } else {
            let sample = text.hasSuffix("\n") ? (text + " ") : text
            let style = NSMutableParagraphStyle()
            style.lineBreakMode = .byWordWrapping
            let rect = (sample as NSString).boundingRect(
                with: NSSize(width: textW, height: maxH),
                options: [.usesLineFragmentOrigin],
                attributes: [.font: font, .paragraphStyle: style]
            )
            measuredH = max(lineH, ceil(rect.height))
        }
        return min(maxH, max(minH, measuredH + insetH))
    }

    @MainActor
    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: AssistantComposerInput
        fileprivate weak var textView: ComposerNSTextView?
        var programmaticChange = false
        var lastFocusTrigger = 0

        init(_ parent: AssistantComposerInput) {
            self.parent = parent
        }

        func textDidChange(_ notification: Notification) {
            guard let tv = textView else { return }
            if !programmaticChange {
                parent.text = tv.string
                parent.onTypedEdit()
            }
        }

        func textView(_ textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
            // Leave active CJK / IME marked-text composition untouched.
            if textView.hasMarkedText() {
                return false
            }

            if commandSelector == #selector(NSResponder.insertTab(_:)) {
                let current = textView.string.trimmingCharacters(in: .whitespacesAndNewlines)
                let offer = parent.suggestion.trimmingCharacters(in: .whitespacesAndNewlines)
                if current.isEmpty, !offer.isEmpty {
                    applyString(offer, to: textView)
                }
                // Keep focus inside the chat composer rather than jumping into main-panel fields.
                return true
            }

            if commandSelector == #selector(NSResponder.moveUp(_:)) {
                let sel = textView.selectedRange()
                if sel.length == 0 && isOnFirstLine(textView, at: sel.location),
                   let prev = parent.onHistory(true) {
                    applyString(prev, to: textView)
                    return true
                }
                return false
            }

            if commandSelector == #selector(NSResponder.moveDown(_:)) {
                let sel = textView.selectedRange()
                if sel.length == 0 && isOnLastLine(textView, at: sel.location),
                   let next = parent.onHistory(false) {
                    applyString(next, to: textView)
                    return true
                }
                return false
            }

            if commandSelector == #selector(NSResponder.insertNewline(_:)) {
                let flags = NSApp.currentEvent?.modifierFlags ?? []
                if flags.contains(.shift) || flags.contains(.option) {
                    textView.insertNewlineIgnoringFieldEditor(nil)
                    return true
                }
                parent.onSubmit()
                return true
            }

            return false
        }

        private func applyString(_ value: String, to tv: NSTextView) {
            programmaticChange = true
            tv.string = value
            let end = (value as NSString).length
            tv.setSelectedRange(NSRange(location: end, length: 0))
            parent.text = value
            programmaticChange = false
        }

        private func isOnFirstLine(_ tv: NSTextView, at location: Int) -> Bool {
            let ns = tv.string as NSString
            let clamped = min(max(0, location), ns.length)
            return !ns.substring(to: clamped).contains("\n")
        }

        private func isOnLastLine(_ tv: NSTextView, at location: Int) -> Bool {
            let ns = tv.string as NSString
            let clamped = min(max(0, location), ns.length)
            return !ns.substring(from: clamped).contains("\n")
        }
    }
}

// MARK: - Scroll bottom tracking (non-Observable so raw scroll geometry never re-renders body)

struct AssistantBottomOffsetKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = nextValue()
    }
}

final class AssistantTranscriptScrollTracker {
    var bottomMaxY: CGFloat = 0
    var viewportHeight: CGFloat = 0
}

struct AssistantWorkingClock: View {
    let started: Date
    let activity: String

    var body: some View {
        TimelineView(.periodic(from: started, by: 1.0)) { tl in
            let elapsed = max(0, Int(tl.date.timeIntervalSince(started)))
            HStack(spacing: 5) {
                ProgressView().controlSize(.mini)
                Text(activity).lineLimit(1).truncationMode(.middle)
                if elapsed > 0 {
                    Text("· \(elapsed)s").monospacedDigit()
                }
            }
            .font(.system(size: 10.5))
            .foregroundStyle(Theme.mutedText)
        }
    }
}

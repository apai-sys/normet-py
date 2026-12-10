import AppKit
import Observation
import SwiftUI
import UniformTypeIdentifiers

private extension KeyedDecodingContainer {
    func d<T: Decodable>(_ k: Key, _ fallback: T) throws -> T { try decodeIfPresent(T.self, forKey: k) ?? fallback }
    func o<T: Decodable>(_ k: Key) throws -> T? { try decodeIfPresent(T.self, forKey: k) }
}

// MARK: - Assistant wire models

extension AssistantModel: Decodable {
    private enum CodingKeys: String, CodingKey { case name, label, detail, alive, efforts }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.d(.name, ""); label = try c.d(.label, name); detail = try c.o(.detail); alive = try c.o(.alive); efforts = try c.d(.efforts, [])
    }
}

extension AssistantProvider: Decodable {
    private enum CodingKeys: String, CodingKey {
        case id, label, kind, models, installed, address, hpc, custom
        case needsKey = "needs_key", hasKey = "has_key", keySet = "key_set", keyEnv = "key_env"
        case savedAddress = "saved_address", defaultModel = "default_model", baseURL = "base_url"
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.d(.id, ""); label = try c.d(.label, id); kind = try c.d(.kind, "api")
        models = try c.d(.models, []); keySet = try c.d(.keySet, false); installed = try c.d(.installed, true)
        needsKey = try c.o(.needsKey); hasKey = try c.o(.hasKey); custom = try c.o(.custom); hpc = try c.o(.hpc)
        keyEnv = try c.o(.keyEnv); address = try c.o(.address); savedAddress = try c.o(.savedAddress)
        defaultModel = try c.o(.defaultModel); baseURL = try c.o(.baseURL)
    }
}

struct AssistantProviderList: Decodable, Sendable {
    var providers: [AssistantProvider] = [], agents: [AssistantProvider] = []; var selected = ""
    enum CodingKeys: String, CodingKey { case providers, agents, selected }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        providers = try c.d(.providers, [])
        agents = (try c.d(.agents, [AssistantProvider]())).map {
            AssistantProvider(id: "cli:" + $0.id, label: $0.label, kind: "cli", models: $0.models, keySet: true, installed: $0.installed)
        }
        selected = try c.d(.selected, "")
    }
    var merged: [AssistantProvider] { providers + agents }
}

struct AssistantModelList: Decodable, Sendable {
    var provider = ""; var kind, error, baseURL: String?; var ok: Bool?; var models: [AssistantModel] = []
    enum CodingKeys: String, CodingKey { case provider, kind, ok, error, models, baseURL = "base_url" }
    private enum LegacyKeys: String, CodingKey { case providerID = "provider_id" }
    init(provider: String, kind: String? = nil, ok: Bool? = nil, error: String? = nil, baseURL: String? = nil, models: [AssistantModel] = []) {
        self.provider = provider; self.kind = kind; self.ok = ok; self.error = error; self.baseURL = baseURL; self.models = models
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self), l = try decoder.container(keyedBy: LegacyKeys.self)
        provider = try c.o(.provider) ?? l.o(.providerID) ?? ""
        kind = try c.o(.kind); ok = try c.o(.ok); error = try c.o(.error); baseURL = try c.o(.baseURL); models = try c.d(.models, [])
    }
}

struct AssistantServerEntry: Decodable, Sendable, Equatable { var address: String; var key = false }

struct AssistantSettingsPayload: Decodable, Sendable {
    var modelSpec = "", effort = "medium", effortAPI = "auto", saveFolder = ""
    var typed: [String] = []; var address: [String: String] = [:]; var servers: [String: AssistantServerEntry] = [:]
    var textZoom: Double = 0; var auto = false; var hasKey: [String: Bool] = [:]
    enum CodingKeys: String, CodingKey {
        case effort, typed, address, servers, auto
        case modelSpec = "model_spec", effortAPI = "effort_api", textZoom = "text_zoom", saveFolder = "save_folder", hasKey = "has_key"
    }
    init() {}
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelSpec = try c.d(.modelSpec, ""); effort = try c.d(.effort, "medium"); effortAPI = try c.d(.effortAPI, "auto")
        typed = try c.d(.typed, []); address = try c.d(.address, [:]); servers = try c.d(.servers, [:])
        textZoom = try c.d(.textZoom, 0); saveFolder = try c.d(.saveFolder, ""); auto = try c.d(.auto, false); hasKey = try c.d(.hasKey, [:])
    }
}

private struct SessionStart: Decodable, Sendable { let sessionID: String; enum CodingKeys: String, CodingKey { case sessionID = "session_id" } }
struct AssistantNameAdjudication: Decodable, Equatable, Sendable { let index: Int; let name, basis: String; let starred: Bool }
struct AssistantClaimFlag: Codable, Equatable, Sendable, Identifiable { var id: String { "\(metric)=\(claimed)" }; let metric, claimed: String; var reason = "" }
struct AssistantClaimAudit: Codable, Equatable, Sendable { let status: String; let checked, matched: Int; var flagged: [AssistantClaimFlag] = []; var summary = "" }

struct AssistantEvent: Decodable, Sendable {
    let type: String
    var id, text, name, args, results, kind, bundle, derivedFrom, example, data: String?
    var error, carriedOut: Bool?; var input, output, factors, bend, checked, matched: Int?
    var target, confidence, reasons, changeIf, bendSummary, path, autoFolder: String?
    var predictors, items, names, profiles: [String]?
    var jobID, title, dataURL, lang, spec, summary, status: String?
    var adjudication: [AssistantNameAdjudication]?; var aValue: Double?; var flagged: [AssistantClaimFlag]?
    enum CodingKeys: String, CodingKey {
        case id, type, text, name, args, error, input, output, results, kind, bundle, example, data
        case derivedFrom = "derived_from", factors, target, predictors, confidence, reasons, bend
        case changeIf = "change_if", bendSummary = "bend_summary", carriedOut = "carried_out"
        case path, items, names, adjudication, lang, profiles, spec, summary, title
        case autoFolder = "auto_folder", jobID = "job_id", dataURL = "data_url", aValue = "a_value", status, checked, matched, flagged
    }
}

struct AssistantStep: Identifiable, Equatable, Sendable {
    let id, name: String; var args = "", output = "", progress = ""; var isError = false, completed = false; var startedAt, finishedAt: Date?
    init(id: String, name: String, args: String = "", output: String = "", isError: Bool = false, completed: Bool = false, startedAt: Date? = nil, finishedAt: Date? = nil) {
        self.id = id; self.name = name; self.args = args; self.output = output; self.isError = isError; self.completed = completed; self.startedAt = startedAt; self.finishedAt = finishedAt
    }
    var callLine: String { args.isEmpty ? name : "\(name)(\(args))" }
    var elapsedSeconds: TimeInterval? { startedAt.flatMap { s in finishedAt.map { max(0, $0.timeIntervalSince(s)) } } }
}

struct AssistantAttachment: Identifiable, Equatable, Sendable {
    enum Kind: String, Codable, Sendable { case file, image }
    let id = UUID(); let kind: Kind; let name: String; var path, mediaType, dataURL: String?
}

struct AssistantSlashCommand: Identifiable, Equatable, Sendable {
    let id, symbol, titleEn, titleZh, promptEn, promptZh: String; var localAction: String? = nil
    static let all: [AssistantSlashCommand] = [
        .init(id: "/inspect", symbol: "tablecells", titleEn: "Inspect dataset", titleZh: "检查数据集",
              promptEn: "Inspect the open table's coverage, gaps, variable roles and its correlation with the target.",
              promptZh: "检查当前表格的覆盖范围、缺失、变量角色，以及各变量与目标的相关性。"),
        .init(id: "/setup", symbol: "slider.horizontal.3", titleEn: "Propose a set-up", titleZh: "推荐建模设置",
              promptEn: "Inspect the table and propose a target and predictor set for the model.",
              promptZh: "查看表格并推荐目标变量与预测变量组合。"),
        .init(id: "/train", symbol: "point.3.connected.trianglepath.dotted", titleEn: "Train and read the fit", titleZh: "训练并解读拟合",
              promptEn: "Train the model with this set-up, read the fit, and say what would improve it.",
              promptZh: "用当前设置训练模型，解读拟合结果，并说明如何改进。"),
        .init(id: "/normalise", symbol: "waveform.path.ecg", titleEn: "Normalise the record", titleZh: "归一化整段记录",
              promptEn: "Normalise the record with this model and summarise the result.",
              promptZh: "用这个模型归一化整段记录并总结结果。"),
        .init(id: "/diagnose", symbol: "stethoscope", titleEn: "One-shot full diagnosis", titleZh: "一键全面诊断",
              promptEn: "Run full_diagnosis() on the active run/table to evaluate model fit, causal-physics diagnostics (thermal mediation T->E->Y, diurnal BLH EIV leakage), and trend in one pass.",
              promptZh: "对当前运行或数据表调用 full_diagnosis()，一次性并行完成模型拟合、热力双向因果中介审计、夜间 BLH 测量误差审计与趋势检验并给出结论。"),
        .init(id: "/mediation", symbol: "thermometer.medium", titleEn: "Audit thermal mediation (T→E→Y)", titleZh: "审计热力双向因果",
              promptEn: "Audit thermal bidirectional causality (T->E->Y heating/BVOC mediation) on the active dataset and recommend standard back-door (Estimand A) vs decoupled direct thermal (Estimand C).",
              promptZh: "审计当前数据集的热力双向因果中介效应（冬季供暖/夏季挥发 T→E→Y），并比较标准后门调整（估计量 A）与解耦直接热效应（估计量 C）。"),
        .init(id: "/eiv", symbol: "cloud.fog", titleEn: "Audit diurnal BLH EIV leakage", titleZh: "审计夜间 BLH 测量误差",
              promptEn: "Audit diurnal reanalysis BLH errors-in-variables (nocturnal proxy leakage) on the active dataset and recommend SIMEX attenuation correction or zero-sonde latent BLH fusion.",
              promptZh: "审计再分析资料夜间 BLH 测量误差（Errors-in-Variables）与残差泄漏，并给出 SIMEX 或无探空潜变量 BLH 融合建议。"),
        .init(id: "/decompose", symbol: "chart.bar.doc.horizontal", titleEn: "Decompose the signal", titleZh: "分解信号",
              promptEn: "Decompose the emission signal and summarise its components and trend.",
              promptZh: "分解排放信号，并总结各分量与趋势。"),
        .init(id: "/publish", symbol: "shippingbox", titleEn: "Report & reproducible bundle", titleZh: "生成报告与可复现包",
              promptEn: "Draft publication-ready Methods and Interpretation sections, write the HTML report, and offer to save the reproducible script and .normet session bundle.",
              promptZh: "起草方法段落与结果解读，生成 HTML 报告，并打包保存可复现脚本与 .normet 会话文件。"),
        .init(id: "/figure", symbol: "photo", titleEn: "Inspect figures", titleZh: "查看分析图像",
              promptEn: "Render and inspect the key figures (view_figure) and summarise what stands out.",
              promptZh: "调用 view_figure 查看关键图像，并总结值得关注的模式。"),
        .init(id: "/jobs", symbol: "list.bullet.rectangle", titleEn: "Check running jobs", titleZh: "查看运行中的任务",
              promptEn: "Check the jobs panel and report the state of every running or recent job.",
              promptZh: "查看任务面板，并报告每个运行中或近期任务的进展。"),
        .init(id: "/report", symbol: "doc.richtext", titleEn: "Draft report text", titleZh: "起草报告正文",
              promptEn: "Draft the methods paragraph and the result summary for the report.",
              promptZh: "为报告起草方法段落与结果摘要。"),
        .init(id: "/export", symbol: "square.and.arrow.up", titleEn: "Export Markdown", titleZh: "导出为 Markdown", promptEn: "", promptZh: "", localAction: "export"),
        .init(id: "/new", symbol: "square.and.pencil", titleEn: "New chat", titleZh: "开启新对话", promptEn: "", promptZh: "", localAction: "new"),
    ]

    static func matching(_ draft: String) -> [AssistantSlashCommand] {
        guard draft.hasPrefix("/"), !draft.contains("\n"), !draft.contains(" ") else { return [] }
        let token = draft.lowercased()
        if token == "/" { return all }
        let needle = String(token.dropFirst())
        return all.filter { $0.id.hasPrefix(token) || $0.titleEn.lowercased().contains(needle) || $0.titleZh.contains(needle) }
    }

    static func expand(_ raw: String, lang: Language) -> (localAction: String?, prompt: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") else { return (nil, trimmed) }
        let parts = trimmed.split(separator: " ", maxSplits: 1).map(String.init)
        let cmd = parts[0].lowercased(), rest = parts.count > 1 ? parts[1].trimmingCharacters(in: .whitespacesAndNewlines) : ""
        if cmd == "/md" || cmd == "/export" { return ("export", "") }
        if cmd == "/clear" || cmd == "/new" { return ("new", "") }
        if cmd == "/trend" {
            let base = lang.text("Run Mann-Kendall and Theil-Sen trend analysis with block-bootstrap uncertainty on the normalised series.",
                                 "对去气象序列执行 Mann-Kendall 与 Theil-Sen 趋势检验（含块自举置信区间）。")
            return (nil, rest.isEmpty ? base : "\(base) \(rest)")
        }
        guard let found = all.first(where: { $0.id == cmd }) else { return (nil, trimmed) }
        if let action = found.localAction { return (action, "") }
        let base = lang.text(found.promptEn, found.promptZh)
        return (nil, rest.isEmpty ? base : "\(base) \(rest)")
    }
}

struct AssistantFigure: Codable, Equatable, Sendable, Identifiable {
    var id: String { "\(kind)|\(path ?? title)" }; let kind, title: String; var dataURL = ""; var path: String? = nil
    enum CodingKeys: String, CodingKey { case kind, title, path, dataURL = "data_url" }
}

struct AssistantHistorySummary: Codable, Equatable, Sendable, Identifiable {
    let id, title: String; var createdAt: Double = 0, updatedAt: Double = 0
    var provider = "", model = "", dataset = "", results = ""; var messageCount = 0, usageIn = 0, usageOut = 0
    enum CodingKeys: String, CodingKey {
        case id, title, provider, model, dataset, results
        case createdAt = "created_at", updatedAt = "updated_at", messageCount = "message_count", usageIn = "usage_in", usageOut = "usage_out"
    }
}

struct AssistantHistoryList: Codable, Sendable { let sessions: [AssistantHistorySummary] }
struct AssistantHistoryStepDTO: Codable, Sendable {
    var name = "", call = ""; var error = false
    enum CodingKeys: String, CodingKey { case name, call, error }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.d(.name, ""); call = try c.d(.call, name); error = try c.d(.error, false)
    }
}
struct AssistantHistoryMessageDTO: Codable, Sendable {
    let role: String; var text = ""; var reasoning: String? = nil; var steps: [AssistantHistoryStepDTO]? = nil
    var figures: [AssistantFigure]? = nil; var notes: [String]? = nil
    enum CodingKeys: String, CodingKey { case role, text, reasoning, steps, figures, notes }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        role = try c.d(.role, "assistant"); text = try c.d(.text, ""); reasoning = try c.o(.reasoning)
        steps = try c.o(.steps); figures = try c.o(.figures); notes = try c.o(.notes)
    }
}
struct AssistantHistoryRecord: Codable, Sendable {
    let id: String; var title = "", provider = "", model = "", dataset = "", results = ""
    var createdAt: Double = 0, updatedAt: Double = 0; var usageIn = 0, usageOut = 0; var messages: [AssistantHistoryMessageDTO] = []
    enum CodingKeys: String, CodingKey {
        case id, title, provider, model, dataset, results, messages
        case createdAt = "created_at", updatedAt = "updated_at", usageIn = "usage_in", usageOut = "usage_out"
    }
}
struct AssistantHistoryLoadResponse: Codable, Sendable { let session: AssistantHistoryRecord }
struct AssistantHistorySaveResponse: Codable, Sendable { let session: AssistantHistorySummary }
struct AssistantHistoryExportResponse: Codable, Sendable { let markdown: String }
struct AssistantHistoryBundleResponse: Codable, Sendable { let path: String; let figures: Int }

struct AssistantFit: Equatable, Sendable {
    let path: String; let kind: String?; var summary = ""; var derivedFrom: String? = nil
    var isRunArchive: Bool { kind == "run" || (path as NSString).pathExtension.lowercased() == "joblib" }
}
struct AssistantProposal: Equatable, Sendable {
    let factors: Int; let target: String; let predictors: [String]; let confidence, reasons, changeIf: String
    let bend: Int?; let bendSummary: String?; let carriedOut: Bool; var applied = false; var appliedTarget: String? = nil
}
struct AssistantNamesProposal: Equatable, Sendable {
    let names: [String]; let reasons, results: String; let adjudication: [AssistantNameAdjudication]
    let carriedOut: Bool; var applied = false; var appliedPath, applyError: String?
}
struct AssistantInterpretationProposal: Equatable, Sendable {
    let text, reasons, lang, results: String; let carriedOut: Bool; var applied = false; var applyError: String? = nil
}
struct AssistantConstraintsProposal: Equatable, Sendable {
    let profiles: [String]; let aValue: Double; let spec, summary, reasons, results: String; var applied = false
}
struct AssistantOpening: Equatable, Sendable { let path, reasons: String; let carriedOut: Bool; var applied = false; var openError: String? = nil }
struct AssistantSave: Equatable, Sendable {
    let items: [String]; let reasons, results: String; var carriedOut = false, autoFolder = "", applied = false, isSaving = false
    var savedNote, saveError: String?; var savedFolder = ""
}
struct AssistantPoll: Decodable, Sendable {
    let events: [AssistantEvent]; let active: Bool
    enum CodingKeys: String, CodingKey { case events, active }
    private enum LegacyKeys: String, CodingKey { case running }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self), l = try decoder.container(keyedBy: LegacyKeys.self)
        events = try c.d(.events, []); active = try c.o(.active) ?? l.o(.running) ?? false
    }
}

extension JSONValue {
    func decoded<T: Decodable>(_ type: T.Type) throws -> T { try JSONDecoder().decode(type, from: try JSONEncoder().encode(self)) }
}

enum AssistantNextSuggestion {
    private static let nextRegex = try! NSRegularExpression(pattern: #"\s*<!--\s*next:\s*(.*?)\s*-->\s*"#, options: [.caseInsensitive, .dotMatchesLineSeparators])

    static func split(_ raw: String) -> (clean: String, next: String?) {
        guard !raw.isEmpty else { return (raw, nil) }
        let ns = raw as NSString, full = NSRange(location: 0, length: ns.length)
        guard let last = nextRegex.matches(in: raw, range: full).last, last.numberOfRanges > 1 else { return (raw, nil) }
        let captured = ns.substring(with: last.range(at: 1)).components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }.joined(separator: " ")
        let cleaned = nextRegex.stringByReplacingMatches(in: raw, range: full, withTemplate: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        return (cleaned, captured.isEmpty ? nil : captured)
    }

    static func withoutPartial(_ live: String) -> String {
        let (clean, _) = split(live)
        if let open = clean.range(of: "<!--", options: .backwards), clean[open.lowerBound...].range(of: "-->") == nil {
            return String(clean[..<open.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return clean
    }
}

// MARK: - Transcript

struct ChatMessage: Identifiable, Equatable, Sendable {
    enum Role: Equatable, Sendable { case user, assistant, divider }
    let id = UUID(); let role: Role
    var text = "", rawText = "", reasoning = ""; var steps: [String] = []; var stepItems: [AssistantStep] = []
    var notes: [String] = []; var failed = false, interrupted = false; var attachments: [AssistantAttachment] = []
    var figures: [AssistantFigure] = []; var fits: [AssistantFit] = []; var proposals: [AssistantProposal] = []
    var namesProposals: [AssistantNamesProposal] = []; var interpretations: [AssistantInterpretationProposal] = []
    var constraintProposals: [AssistantConstraintsProposal] = []; var openings: [AssistantOpening] = []
    var saves: [AssistantSave] = []; var claimAudit: AssistantClaimAudit? = nil

    init(role: Role, text: String = "") { self.role = role; self.text = text; self.rawText = text }

    var searchableText: String {
        ([text, reasoning] + notes
         + stepItems.flatMap { [$0.callLine, $0.output, $0.progress] }
         + proposals.flatMap { [$0.target, $0.predictors.joined(separator: " "), $0.reasons, $0.changeIf, $0.bendSummary ?? ""] }
         + namesProposals.flatMap { [$0.names.joined(separator: " "), $0.reasons] }
         + interpretations.flatMap { [$0.text, $0.reasons] }
         + constraintProposals.flatMap { [$0.spec, $0.summary, $0.reasons] }
         + openings.flatMap { [$0.path, $0.reasons] }
         + saves.flatMap { [$0.reasons, $0.savedNote ?? ""] }
         + figures.flatMap { [$0.title, $0.kind] } + fits.map(\.path)).joined(separator: "\n")
    }

    var transcriptEntry: String {
        if role == .divider { return "— \(text) —" }
        if role == .user { return "› " + text }
        var parts = stepItems.map { "● " + $0.callLine + ($0.isError && !$0.output.isEmpty ? "\n⎿ " + String($0.output.prefix(400)) : "") }
        for p in proposals {
            parts.append("Recommended setup: target \(p.target); predictors " + p.predictors.joined(separator: ", "))
            if !p.reasons.isEmpty { parts.append(p.reasons) }
            if !p.changeIf.isEmpty { parts.append("What would change this call: \(p.changeIf)") }
        }
        parts += namesProposals.map { "Proposed factor names: " + $0.names.joined(separator: ", ") }
            + constraintProposals.map { "Proposed constraints: \($0.spec) (a-value \($0.aValue))" }
            + interpretations.map { "Proposed interpretation:\n\($0.text)" }
            + openings.map { "Open: \($0.path)" } + saves.map { "Save: " + $0.items.joined(separator: ", ") }
            + figures.map { "[Figure: \($0.title)]" } + fits.map { "Results: \($0.path)" }
            + notes.filter { !$0.isEmpty }.map { "· " + $0 }
        let body = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !body.isEmpty { parts.append("Normet:\n" + body) }
        return parts.joined(separator: "\n")
    }
}

// MARK: - Chat model

@MainActor @Observable final class ChatModel {
    var providers: [AssistantProvider] = []; var provider: AssistantProvider?
    var model = ""; var effort = ""; var apiKey = ""; var baseURL = ""; var auto = false; var arbiter = false
    var draft = ""; var pendingAttachments: [AssistantAttachment] = []; var composerFocusRequest = 0; var openHistoryRequest = 0
    var messages: [ChatMessage] = []; var sending = false; var error: String?; var transcriptRevision = 0
    var currentActivity = ""; var turnStartedAt: Date?; var usageIn = 0; var usageOut = 0; var modelSuggestion: String?
    var typedHistory: [String] = []; private var typedIndex: Int?; private var typedDraft = ""
    var textZoom: Double = 0; var saveFolder = ""; var savedAddresses: [String: String] = [:]
    var savedServers: [String: AssistantServerEntry] = [:]; var hasKeyByProvider: [String: Bool] = [:]
    private var savedModelSpec = ""; private var savedEffortCLI = "medium"; private var savedEffortAPI = "auto"; private var settingsLoaded = false
    var consentedPairs: Set<String> = []; var pendingNotes: [String] = []; var catalogue: AssistantModelList?
    var readingModels = false; var readingProviders = false; var archiveID = ChatModel.makeArchiveID()
    var savedSessions: [AssistantHistorySummary] = []; var loadingHistory = false
    private var sessionID: String?; private var lastClient: BridgeClient?; private var pollTask: Task<Void, Never>?
    private var loadModelsGeneration = 0; private var settingsSaveQueue: Task<Void, Never>?; private var cancelBeforeStart = false
    private var pushWaiters: [CheckedContinuation<Void, Never>] = []; private var pendingPushSignal = false
    private var pendingSeedHistory: [[String: JSONValue]]?; private var ownRun: AssistantFit?; private var seenChanges = 0
    @ObservationIgnored private weak var lastApp: AppModel?

    static func makeArchiveID() -> String { String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12)).lowercased() }
    var modelChoices: [AssistantModel] { (provider?.isServer == true ? catalogue?.models : nil).flatMap { $0.isEmpty ? nil : $0 } ?? provider?.models ?? [] }
    var efforts: [String] { modelChoices.first { $0.name == model }?.efforts ?? [] }
    var pickerEfforts: [String] { let raw = efforts; return raw.isEmpty ? [] : (provider?.isServer == true && !raw.contains("auto") ? ["auto"] + raw : raw) }
    func hasSavedKey(for id: String) -> Bool { hasKeyByProvider[id] == true || providers.first { $0.id == id }?.hasStoredKey == true }

    // MARK: - Consent & push wake-up

    private func consentKey(_ app: AppModel) -> String? {
        guard let t = app.table, let p = provider else { return nil }
        return "\((t.source as NSString).lastPathComponent)|\(p.id)"
    }
    func needsDataConsent(_ app: AppModel) -> Bool { guard let p = provider, !p.isLocal, let k = consentKey(app) else { return false }; return !consentedPairs.contains(k) }
    func grantDataConsent(_ app: AppModel) { if let k = consentKey(app) { consentedPairs.insert(k) } }
    func revokeDataConsent(_ app: AppModel) { if let k = consentKey(app) { consentedPairs.remove(k) } }
    func hasDataConsent(_ app: AppModel) -> Bool { consentKey(app).map(consentedPairs.contains) ?? false }

    func consentHostDescription(_ app: AppModel) -> String {
        guard let p = provider else { return "" }
        let L = app.language
        switch p.id {
        case "claude-code": return L.text("Anthropic, through Claude Code and your sign-in", "Anthropic（通过 Claude Code 及你的账号）")
        case "codex": return L.text("OpenAI, through Codex and your ChatGPT sign-in", "OpenAI（通过 Codex 及你的账号）")
        case "copilot": return L.text("GitHub, through Copilot CLI and your sign-in", "GitHub（通过 Copilot CLI 及你的账号）")
        case "agy": return L.text("Google, through agy and your subscription", "Google（通过 agy 及你的订阅）")
        default:
            if p.isForwarded { return L.text("\(p.id), your job on that cluster through hpc-agent's tunnel", "\(p.id)（通过 hpc-agent 隧道连接的集群作业）") }
            let addr = baseURL.isEmpty ? (p.savedAddress ?? p.address ?? p.id) : baseURL
            return URL(string: addr)?.host ?? addr
        }
    }

    func notifyPushEvent(sessionID pushedID: String?) {
        guard pushedID == nil || pushedID == sessionID else { return }
        if pushWaiters.isEmpty { pendingPushSignal = true } else { resumePushWaiters() }
    }
    private func resumePushWaiters() { let w = pushWaiters; pushWaiters.removeAll(); w.forEach { $0.resume() } }
    private func waitForPushOrFallback(nanoseconds: UInt64) async {
        if pendingPushSignal { pendingPushSignal = false; return }
        let dog = Task { @MainActor [weak self] in try? await Task.sleep(nanoseconds: nanoseconds); if !Task.isCancelled { self?.resumePushWaiters() } }
        await withTaskCancellationHandler {
            await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                if pendingPushSignal { pendingPushSignal = false; c.resume() } else { pushWaiters.append(c) }
            }
        } onCancel: { Task { @MainActor [weak self] in self?.resumePushWaiters() } }
        dog.cancel()
    }
    func invalidateSessionForEngineRestart() { let was = sending; detach(); if was { settleLastReply(markInterrupted: true) } }

    // MARK: - History & suggestions

    func historyStep(up: Bool, currentDraft: String) -> String? {
        guard !typedHistory.isEmpty else { return nil }
        if up {
            if let idx = typedIndex { if idx > 0 { typedIndex = idx - 1 } } else { typedDraft = currentDraft; typedIndex = typedHistory.count - 1 }
            return typedIndex.map { typedHistory[$0] }
        }
        guard let idx = typedIndex else { return nil }
        if idx < typedHistory.count - 1 { typedIndex = idx + 1; return typedHistory[idx + 1] }
        typedIndex = nil; return typedDraft
    }

    func recordTyped(_ prompt: String, _ app: AppModel?) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if typedHistory.last != trimmed { typedHistory.append(trimmed); if typedHistory.count > 50 { typedHistory.removeFirst(typedHistory.count - 50) } }
        resetHistoryNavigation()
        if let app { saveSettings(app, ["typed_append": .string(trimmed)]) }
    }
    func resetHistoryNavigation() { typedIndex = nil; typedDraft = "" }

    func suggestedPrompt(_ app: AppModel) -> String {
        if sending { return "" }
        if let next = modelSuggestion?.trimmingCharacters(in: .whitespacesAndNewlines), !next.isEmpty { return next }
        let L = app.language
        if app.table == nil { return L.text("What data do I need to train a model?", "训练模型需要哪些数据？") }
        if app.target.isEmpty { return L.text("Inspect the table and propose a target and predictors.", "查看表格并推荐目标与预测变量。") }
        if app.trained == nil { return L.text("Train the model with this set-up and read the fit.", "用这套设置训练模型并解读拟合结果。") }
        if app.normalisedPath == nil { return L.text("Normalise the record with this model and summarise it.", "用这个模型归一化整段记录并总结结果。") }
        return L.text("Decompose the emission signal and summarise the trend.", "分解排放信号并总结趋势。")
    }

    func welcomePrompts(_ app: AppModel) -> [String] {
        let L = app.language
        if app.table == nil {
            return [L.text("What data do I need to train a model?", "训练模型需要哪些数据？"),
                    L.text("Summarize what the current workspace holds.", "总结当前工作区已有哪些内容。"),
                    L.text("How do I choose a target and predictors?", "我该如何选择目标变量与预测变量？")]
        }
        if app.target.isEmpty {
            return [L.text("Inspect the table and propose a target and predictors.", "查看表格并推荐目标与预测变量。"),
                    L.text("Which meteorological covariates should I use?", "应该选哪些气象协变量？"),
                    L.text("Summarize the table's coverage and gaps.", "总结表格的覆盖范围与缺失情况。")]
        }
        if app.trained == nil {
            return [L.text("Train the model with this set-up and read the fit.", "用这套设置训练模型并解读拟合结果。"),
                    L.text("Which predictors carry most of the signal?", "哪些预测变量贡献了主要信号？"),
                    L.text("Say what would improve this fit.", "说明如何改进当前拟合。")]
        }
        return [L.text("Read the fit and say what would improve it.", "解读拟合结果并说明如何改进。"),
                L.text("Normalise the record with this model.", "用这个模型归一化整段记录。"),
                L.text("Decompose the emission signal and summarize the trend.", "分解排放信号并总结趋势。")]
    }

    func zoomBy(_ step: Double, _ app: AppModel?) {
        let next = step == 0 ? 0.0 : max(-4.0, min(8.0, textZoom + step))
        guard next != textZoom else { return }
        textZoom = next; if let app { saveSettings(app, ["text_zoom": .double(next)]) }
    }
    func transcriptPlainText() -> String { messages.map(\.transcriptEntry).filter { !$0.isEmpty }.joined(separator: "\n\n") }

    // MARK: - Settings & providers

    func applySettingsPayload(_ s: AssistantSettingsPayload) {
        savedModelSpec = s.modelSpec; savedEffortCLI = s.effort; savedEffortAPI = s.effortAPI
        typedHistory = Array(s.typed.suffix(50)); savedAddresses = s.address; savedServers = s.servers
        textZoom = s.textZoom; saveFolder = s.saveFolder; hasKeyByProvider = s.hasKey
        if !sending { auto = s.auto }
    }

    func adoptSessionChoice(providerID: String, model: String, baseURL: String) {
        guard !providerID.isEmpty else { return }
        savedModelSpec = model.isEmpty ? providerID : modelSpec(providerID, model)
        if !baseURL.isEmpty { savedAddresses[providerID] = baseURL }
        if let m = providers.first(where: { $0.id == providerID }) { select(m, preferredModel: model) }
    }

    private func modelSpec(_ id: String, _ m: String) -> String { m.isEmpty ? id : (m.hasPrefix(id + ":") ? m : id + ":" + m) }
    func loadSettings(_ app: AppModel) async { if let p = try? await rpcDecoded(app, "assistant_settings", as: AssistantSettingsPayload.self) { applySettingsPayload(p); settingsLoaded = true } }

    func saveSettings(_ app: AppModel, _ params: [String: JSONValue]) {
        let prev = settingsSaveQueue
        settingsSaveQueue = Task { [weak self] in
            await prev?.value
            if let self, let u = try? await self.rpcDecoded(app, "assistant_save_settings", params, as: AssistantSettingsPayload.self) { self.applySettingsPayload(u) }
        }
    }

    func persistCurrentSelection(_ app: AppModel) {
        guard let p = provider else { return }
        let spec = modelSpec(p.id, model); savedModelSpec = spec
        var payload: [String: JSONValue] = ["model_spec": .string(spec)]
        if !effort.isEmpty {
            if p.isCLI { savedEffortCLI = effort; payload["effort"] = .string(effort) } else { savedEffortAPI = effort; payload["effort_api"] = .string(effort) }
        }
        saveSettings(app, payload)
    }

    func persistProviderConnection(_ app: AppModel, clearKey: Bool = false) {
        guard let p = provider, p.isServer else { return }
        var payload: [String: JSONValue] = ["provider": .string(p.id)]
        if !p.isForwarded { payload["base_url"] = .string(baseURL) }
        if clearKey { apiKey = ""; payload["clear_api_key"] = .bool(true) }
        else { let k = apiKey.trimmingCharacters(in: .whitespacesAndNewlines); if !k.isEmpty { payload["api_key"] = .string(k) } }
        saveSettings(app, payload)
    }

    func saveServer(name: String, address: String, key: String, app: AppModel) async throws {
        var params: [String: JSONValue] = ["server_name": .string(name), "server_address": .string(address), "server_needs_key": .bool(!key.isEmpty)]
        if !key.isEmpty { params["api_key"] = .string(key) }
        applySettingsPayload(try await rpcDecoded(app, "assistant_save_settings", params, as: AssistantSettingsPayload.self))
        await loadProviders(app)
        if let added = providers.first(where: { $0.id == name }) { select(added); persistCurrentSelection(app) }
    }

    func removeServer(_ name: String, _ app: AppModel) async {
        guard let u = try? await rpcDecoded(app, "assistant_save_settings", ["drop_server": .string(name)], as: AssistantSettingsPayload.self) else { return }
        applySettingsPayload(u); await loadProviders(app)
    }

    func loadProviders(_ app: AppModel, fresh: Bool = false) async {
        guard app.isConnected else { return }
        readingProviders = true; defer { readingProviders = false }
        if !settingsLoaded { await loadSettings(app) }
        do {
            let list = try await rpcDecoded(app, "assistant_providers", fresh ? ["fresh": .bool(true)] : [:], as: AssistantProviderList.self)
            providers = list.merged; guard !providers.isEmpty else { return }
            guard let chosen = provider else { if !sending { restoreInitialProvider(selected: list.selected) }; return }
            guard let updated = providers.first(where: { $0.id == chosen.id }) else { if !sending { select(providers.first) }; return }
            provider = updated
            if !sending {
                let valid = (updated.isServer ? modelChoices : updated.models).map(\.name)
                if !valid.isEmpty, !valid.contains(model) { model = valid[0]; onModelChange() }
            }
        } catch { self.error = msg(error) }
    }

    private func restoreInitialProvider(selected: String) {
        let spec = savedModelSpec.isEmpty ? selected : savedModelSpec
        if !spec.isEmpty, let m = providers.filter({ spec == $0.id || spec.hasPrefix($0.id + ":") }).max(by: { $0.id.count < $1.id.count }) {
            let prefix = m.id + ":"
            select(m, preferredModel: spec.hasPrefix(prefix) ? String(spec.dropFirst(prefix.count)) : ""); return
        }
        func score(_ p: AssistantProvider) -> Int {
            switch p.kind { case "hpc": p.models.isEmpty ? 4 : 6; case "local": p.models.isEmpty ? 2 : 5; case "cli": p.installed ? 3 : 0; default: p.hasStoredKey ? 3 : 1 }
        }
        select(providers.max { score($0) < score($1) } ?? providers.first)
    }

    private func resolvedModel(_ preferred: String, in p: AssistantProvider) -> String {
        guard !preferred.isEmpty else { return p.defaultModelName }
        let names = p.models.map(\.name)
        if names.contains(preferred) { return preferred }
        if names.contains(p.id + ":" + preferred) { return p.id + ":" + preferred }
        return names.first { $0.hasSuffix(":" + preferred) } ?? preferred
    }

    func select(_ p: AssistantProvider?, preferredModel: String = "", app: AppModel? = nil, announceSwitch: Bool = true) {
        let changed = provider?.id != p?.id
        provider = p; catalogue = nil; apiKey = ""
        if let p { baseURL = savedAddresses[p.id] ?? p.savedAddress ?? p.address ?? p.baseURL ?? ""; model = resolvedModel(preferredModel, in: p); effort = preferredEffort(for: p, choices: pickerEfforts) }
        else { baseURL = ""; model = ""; effort = "" }
        if changed { resetSession(dividerLabel: announceSwitch && !messages.isEmpty ? switchLabel(app: app) : nil) }
    }

    private func switchLabel(app: AppModel?) -> String {
        let name = [provider?.label, model.isEmpty ? nil : model].compactMap { $0 }.joined(separator: " · ")
        return app?.language.text("New session with \(name)", "已切换至新会话：\(name)") ?? "New session with \(name)"
    }
    private func preferredEffort(for p: AssistantProvider, choices: [String]) -> String {
        guard !choices.isEmpty else { return "" }
        let wanted = p.isCLI ? savedEffortCLI : savedEffortAPI
        return choices.contains(wanted) ? wanted : choices[0]
    }

    func loadModels(_ app: AppModel) async {
        guard let p = provider, p.isServer else { catalogue = nil; return }
        loadModelsGeneration &+= 1; let gen = loadModelsGeneration
        readingModels = true; defer { if gen == loadModelsGeneration { readingModels = false } }
        var params: [String: JSONValue] = ["provider": .string(p.id)]
        if !baseURL.isEmpty { params["base_url"] = .string(baseURL) }
        if !apiKey.isEmpty { params["api_key"] = .string(apiKey) }
        do {
            var list = try await rpcDecoded(app, "assistant_models", params, as: AssistantModelList.self)
            if list.ok == nil { list.ok = (list.error ?? "").isEmpty }
            if list.provider.isEmpty { list.provider = p.id }
            guard !Task.isCancelled, gen == loadModelsGeneration, provider?.id == p.id else { return }
            catalogue = list
            if !sending, list.ok == true {
                if !list.models.contains(where: { $0.name == model }) {
                    if let first = list.models.first(where: { $0.alive != false }) ?? list.models.first { model = first.name; effort = preferredEffort(for: p, choices: pickerEfforts) }
                } else if effort.isEmpty || !pickerEfforts.contains(effort) { effort = preferredEffort(for: p, choices: pickerEfforts) }
            }
        } catch {
            guard !Task.isCancelled, gen == loadModelsGeneration, provider?.id == p.id else { return }
            catalogue = AssistantModelList(provider: p.id, kind: p.isForwarded ? "hpc" : "server", ok: false, error: msg(error))
        }
    }

    func onModelChange(app: AppModel? = nil) {
        effort = provider.map { preferredEffort(for: $0, choices: pickerEfforts) } ?? ""
        resetSession(dividerLabel: messages.isEmpty ? nil : switchLabel(app: app))
    }

    func resetSession(dividerLabel: String? = nil) {
        let wasSending = sending
        pollTask?.cancel(); pollTask = nil; sending = false; currentActivity = ""; turnStartedAt = nil
        if let id = sessionID {
            Task { [weak self] in guard self?.lastApp != nil, let c = self?.lastClient else { return }; _ = try? await c.call("assistant_close", ["session_id": .string(id)]) }
        }
        sessionID = nil; ownRun = nil
        if wasSending { settleLastReply(markInterrupted: true) }
        if let label = dividerLabel, !label.isEmpty, messages.last?.role != .divider { messages.append(ChatMessage(role: .divider, text: label)); transcriptRevision &+= 1 }
    }

    func detach() {
        pollTask?.cancel(); pollTask = nil; resumePushWaiters()
        sending = false; currentActivity = ""; turnStartedAt = nil; sessionID = nil; lastClient = nil; ownRun = nil
    }

    func newChat(_ app: AppModel? = nil) {
        if let app { saveCurrentSession(app) }
        resetSession(); messages = []; pendingAttachments = []; archiveID = Self.makeArchiveID(); pendingSeedHistory = nil
        error = nil; modelSuggestion = nil; pendingNotes = []; usageIn = 0; usageOut = 0; ownRun = nil
        resetHistoryNavigation(); transcriptRevision &+= 1
    }

    // MARK: - Attachments & history archive

    private static let imageExtensions = ["png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"]

    func addFileAttachment(url: URL) {
        guard url.isFileURL, FileManager.default.fileExists(atPath: url.path), !pendingAttachments.contains(where: { $0.path == url.path }), pendingAttachments.count < 8 else { return }
        if let mime = Self.imageExtensions[url.pathExtension.lowercased()] {
            let urlStr = (try? Data(contentsOf: url)).flatMap { $0.count <= 8 * 1024 * 1024 ? "data:\(mime);base64," + $0.base64EncodedString() : nil }
            pendingAttachments.append(AssistantAttachment(kind: .image, name: url.lastPathComponent, path: url.path, mediaType: mime, dataURL: urlStr))
        } else { pendingAttachments.append(AssistantAttachment(kind: .file, name: url.lastPathComponent, path: url.path)) }
    }

    func addPastedImage(_ image: NSImage, name: String = "pasted-image.png") {
        let orig = image.size; guard pendingAttachments.count < 8, orig.width > 0, orig.height > 0 else { return }
        let scale = min(1.0, 1600 / max(orig.width, orig.height))
        let target = NSSize(width: max(1, floor(orig.width * scale)), height: max(1, floor(orig.height * scale)))
        guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(target.width), pixelsHigh: Int(target.height),
                                         bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0) else { return }
        NSGraphicsContext.saveGraphicsState()
        if let ctx = NSGraphicsContext(bitmapImageRep: rep) {
            NSGraphicsContext.current = ctx; ctx.imageInterpolation = .high
            image.draw(in: NSRect(origin: .zero, size: target), from: NSRect(origin: .zero, size: orig), operation: .copy, fraction: 1.0)
        }
        NSGraphicsContext.restoreGraphicsState()
        guard let png = rep.representation(using: .png, properties: [:]) else { return }
        pendingAttachments.append(AssistantAttachment(kind: .image, name: name, path: nil, mediaType: "image/png", dataURL: "data:image/png;base64," + png.base64EncodedString()))
    }
    func removeAttachment(id: UUID) { pendingAttachments.removeAll { $0.id == id } }

    private func historySeedPayload(from list: [ChatMessage]) -> [[String: JSONValue]] {
        list.compactMap { m in
            guard m.role == .user || m.role == .assistant else { return nil }
            let t = m.text.trimmingCharacters(in: .whitespacesAndNewlines)
            return t.isEmpty ? nil : ["role": .string(m.role == .user ? "user" : "assistant"), "text": .string(t)]
        }
    }

    private func exportRecord(_ app: AppModel) -> [String: JSONValue] {
        let msgs: [JSONValue] = messages.map { m in
            var obj: [String: JSONValue] = ["role": .string(m.role == .user ? "user" : (m.role == .divider ? "divider" : "assistant")), "text": .string(m.text)]
            if !m.reasoning.isEmpty { obj["reasoning"] = .string(m.reasoning) }
            if !m.stepItems.isEmpty { obj["steps"] = .array(m.stepItems.map { .object(["name": .string($0.name), "call": .string($0.callLine), "error": .bool($0.isError)]) }) }
            if !m.figures.isEmpty {
                obj["figures"] = .array(m.figures.map { f in
                    var fo: [String: JSONValue] = ["kind": .string(f.kind), "title": .string(f.title), "data_url": .string(f.dataURL)]
                    if let p = f.path { fo["path"] = .string(p) }; return .object(fo)
                })
            }
            return .object(obj)
        }
        return ["id": .string(archiveID), "provider": .string(provider?.id ?? ""), "model": .string(model),
                "dataset": .string((app.table?.source as NSString?)?.lastPathComponent ?? ""),
                "results": .string(resultsRead(app) ?? ""), "usage_in": .int(usageIn), "usage_out": .int(usageOut), "messages": .array(msgs)]
    }

    func saveCurrentSession(_ app: AppModel) {
        guard app.isConnected, messages.contains(where: { $0.role == .user || $0.role == .assistant }) else { return }
        var params = exportRecord(app)
        if let first = messages.first(where: { $0.role == .user && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) {
            let clean = first.text.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            params["title"] = .string(clean.count > 64 ? String(clean.prefix(61)) + "…" : clean)
        }
        Task { [weak self] in
            guard let self, let saved = try? await self.rpcDecoded(app, "assistant_history_save", params, as: AssistantHistorySaveResponse.self) else { return }
            if let idx = self.savedSessions.firstIndex(where: { $0.id == saved.session.id }) { self.savedSessions[idx] = saved.session }
            else { self.savedSessions.insert(saved.session, at: 0) }
        }
    }

    func loadSavedSessions(_ app: AppModel) async {
        guard app.isConnected else { return }
        loadingHistory = true; defer { loadingHistory = false }
        if let res = try? await rpcDecoded(app, "assistant_history_list", as: AssistantHistoryList.self) { savedSessions = res.sessions }
    }

    func restoreSavedSession(id: String, _ app: AppModel) async {
        guard app.isConnected, !sending else { return }
        saveCurrentSession(app)
        do {
            let rec = try await rpcDecoded(app, "assistant_history_load", ["id": .string(id)], as: AssistantHistoryLoadResponse.self).session
            resetSession(); archiveID = rec.id; usageIn = rec.usageIn; usageOut = rec.usageOut
            error = nil; modelSuggestion = nil; pendingNotes = []
            messages = rec.messages.map { dto in
                var m = ChatMessage(role: dto.role == "user" ? .user : (dto.role == "divider" ? .divider : .assistant), text: dto.text)
                if let r = dto.reasoning { m.reasoning = r }
                if let steps = dto.steps { m.stepItems = steps.map { AssistantStep(id: UUID().uuidString, name: $0.name.isEmpty ? $0.call : $0.name, isError: $0.error, completed: true) } }
                if let figs = dto.figures { m.figures = figs }
                return m
            }
            let seeds = historySeedPayload(from: messages); pendingSeedHistory = seeds.isEmpty ? nil : seeds; transcriptRevision &+= 1
        } catch { self.error = msg(error) }
    }

    func deleteSavedSession(id: String, _ app: AppModel) async {
        guard app.isConnected else { return }
        _ = try? await rpc(app, "assistant_history_delete", ["id": .string(id)])
        savedSessions.removeAll { $0.id == id }
    }

    private func pickExportURL(name: String, type: UTType) -> URL? {
        let p = NSSavePanel(); p.nameFieldStringValue = name; p.allowedContentTypes = [type]; p.canCreateDirectories = true
        return p.runModal() == .OK ? p.url : nil
    }

    func exportMarkdown(_ app: AppModel) {
        guard !messages.isEmpty else { return }
        let record = exportRecord(app)
        Task {
            do {
                let res = try await rpcDecoded(app, "assistant_history_export", ["record": .object(record)], as: AssistantHistoryExportResponse.self)
                if let url = pickExportURL(name: "normet_chat_\(archiveID).md", type: .plainText) {
                    try res.markdown.write(to: url, atomically: true, encoding: .utf8)
                    appendSystemNote(app.language.text("Exported conversation to \(url.lastPathComponent).", "已将对话导出为 \(url.lastPathComponent)。"))
                }
            } catch { self.error = msg(error) }
        }
    }

    func exportBundle(_ app: AppModel) {
        guard !messages.isEmpty, let url = pickExportURL(name: "normet_chat_\(archiveID).zip", type: .zip) else { return }
        let record = exportRecord(app)
        Task {
            do {
                let res = try await rpcDecoded(app, "assistant_history_export_bundle", ["path": .string(url.path), "record": .object(record)], as: AssistantHistoryBundleResponse.self)
                appendSystemNote(res.figures > 0
                    ? app.language.text("Exported bundle \(url.lastPathComponent) (\(res.figures) figure(s)).", "已打包导出 \(url.lastPathComponent)（含 \(res.figures) 张图像）。")
                    : app.language.text("Exported bundle \(url.lastPathComponent).", "已打包导出 \(url.lastPathComponent)。"))
            } catch { self.error = msg(error) }
        }
    }

    private func rewind(to index: Int) {
        let prior = Array(messages[..<index]); messages = prior
        let seeds = historySeedPayload(from: prior); pendingSeedHistory = seeds.isEmpty ? nil : seeds; resetSession()
    }
    func regenerateLastReply(_ app: AppModel) {
        guard !sending, let u = messages.lastIndex(where: { $0.role == .user }) else { return }
        let prompt = messages[u].text; rewind(to: u); send(app, prompt, typed: false)
    }
    func editAndResend(messageID: UUID) {
        guard !sending, let i = messages.firstIndex(where: { $0.id == messageID && $0.role == .user }) else { return }
        draft = messages[i].text; rewind(to: i); transcriptRevision &+= 1
    }

    func stop(_ app: AppModel) {
        guard sending else { return }
        currentActivity = app.language.text("Stopping…", "正在停止…")
        guard let id = sessionID else {
            cancelBeforeStart = true; pollTask?.cancel(); pollTask = nil
            sending = false; currentActivity = ""; turnStartedAt = nil; settleLastReply(markInterrupted: true); return
        }
        Task { [weak self] in do { _ = try await self?.rpc(app, "assistant_cancel", ["session_id": .string(id)]) } catch { self?.currentActivity = "" } }
    }

    func setMode(_ app: AppModel) {
        guard let id = sessionID else { return }
        Task { _ = try? await rpc(app, "assistant_set_mode", ["session_id": .string(id), "auto": .bool(auto), "arbiter": .bool(arbiter)]) }
    }
    func syncContext(_ app: AppModel) {
        guard let id = sessionID, !sending else { return }
        Task { _ = try? await rpc(app, "assistant_context", ["session_id": .string(id), "context": context(app)]) }
    }
    func contextLabel(_ app: AppModel) -> String {
        let L = app.language
        var parts = [app.table.map { L.text("Table: ", "表格：") + ($0.source as NSString).lastPathComponent } ?? L.text("Table: none", "表格：无"),
                     L.text("target: ", "目标：") + (app.target.isEmpty ? L.text("none", "无") : app.target)]
        if let run = app.runArchive { parts.append(L.text("run: ", "运行：") + (run as NSString).lastPathComponent) }
        return parts.joined(separator: " · ")
    }
    func resultsRead(_ app: AppModel) -> String? { (ownRun != nil && app.resultsChanges == seenChanges) ? ownRun?.path : app.normalisedPath }
    func lookAtResults(_ app: AppModel) { guard app.resultsChanges != seenChanges else { return }; seenChanges = app.resultsChanges; ownRun = nil }
    func take(_ fit: AssistantFit, _ app: AppModel) { ownRun = fit; if auto, fit.isRunArchive, !fit.path.isEmpty { app.chooseRun(fit.path); seenChanges = app.resultsChanges } }
    func isActive(_ fit: AssistantFit, _ app: AppModel) -> Bool {
        fit.isRunArchive ? (fit.path == app.runArchive || (app.runArchive == nil && fit.path == app.latestRun)) : (fit.path == app.tablePath || fit.path == app.normalisedPath)
    }

    // MARK: - Card actions & receipts

    private func editMessage(_ id: UUID, _ body: (inout ChatMessage) -> Void) {
        if let idx = messages.firstIndex(where: { $0.id == id }) { body(&messages[idx]) }
    }

    func applyProposal(messageID: UUID, index: Int, _ app: AppModel, train: Bool = true) {
        var captured: AssistantProposal?
        editMessage(messageID) { m in
            guard m.proposals.indices.contains(index) else { return }
            captured = m.proposals[index]; m.proposals[index].applied = true; m.proposals[index].appliedTarget = m.proposals[index].target
        }
        guard let p = captured else { return }
        let target = p.target.isEmpty ? app.target : p.target; if !target.isEmpty { app.target = target }
        let cal = Set(AppModel.calendarVariables), wanted = Set(p.predictors).subtracting([target])
        app.covariates = wanted.subtracting(cal); let calPicks = wanted.intersection(cal); if !calPicks.isEmpty { app.timeVariables = calPicks }
        app.panel = .model
        let actor = p.carriedOut ? "carried out" : "applied", autoZH = p.carriedOut ? "自动" : ""
        let predEN = p.predictors.joined(separator: ", "), predZH = p.predictors.joined(separator: "、")
        if train { Task { await app.runTrain() } }
        let suffixEN = train ? "training started." : "the chain's train step fits it."
        let suffixZH = train ? "训练已开始。" : "由流程的训练步骤拟合。"
        pendingNotes.append(app.language.text("[The set-up was \(actor): target \(target); predictors \(predEN); \(suffixEN)]", "[已\(autoZH)应用建模设置：目标 \(target)；预测变量 \(predZH)；\(suffixZH)]"))
    }

    func applyNames(messageID: UUID, index: Int, _ app: AppModel) {
        var captured: AssistantNamesProposal?
        editMessage(messageID) { if $0.namesProposals.indices.contains(index) { captured = $0.namesProposals[index]; $0.namesProposals[index].applyError = nil } }
        guard let prop = captured else { return }
        Task {
            do {
                var params: [String: JSONValue] = ["results": .string(prop.results), "names": .array(prop.names.map { .string($0) })]
                if let sid = sessionID { params["session_id"] = .string(sid) }
                let target = (try await rpc(app, "assistant_apply_names", params)).s("results") ?? prop.results
                editMessage(messageID) { if $0.namesProposals.indices.contains(index) { $0.namesProposals[index].applied = true; $0.namesProposals[index].appliedPath = target } }
                ownRun = AssistantFit(path: target, kind: "run", summary: target, derivedFrom: prop.results)
                pendingNotes.append("[The analyst applied the proposed factor names: \(prop.names.joined(separator: ", ")).]")
            } catch { editMessage(messageID) { if $0.namesProposals.indices.contains(index) { $0.namesProposals[index].applyError = msg(error) } } }
        }
    }

    func applyInterpretation(messageID: UUID, index: Int, _ app: AppModel) {
        var captured: AssistantInterpretationProposal?
        editMessage(messageID) { if $0.interpretations.indices.contains(index) { captured = $0.interpretations[index]; $0.interpretations[index].applyError = nil } }
        guard let prop = captured else { return }
        Task {
            do {
                var params: [String: JSONValue] = ["results": .string(prop.results), "text": .string(prop.text), "lang": .string(prop.lang),
                                                   "model": .string(model), "provider": .string(provider?.id ?? "")]
                if let sid = sessionID { params["session_id"] = .string(sid) }
                _ = try await rpc(app, "assistant_apply_interpretation", params)
                editMessage(messageID) { if $0.interpretations.indices.contains(index) { $0.interpretations[index].applied = true } }
                pendingNotes.append("[The analyst wrote the Interpretation section into the report.]")
            } catch { editMessage(messageID) { if $0.interpretations.indices.contains(index) { $0.interpretations[index].applyError = msg(error) } } }
        }
    }

    func applyConstraints(messageID: UUID, index: Int, _ app: AppModel) {
        var captured: AssistantConstraintsProposal?
        editMessage(messageID) { if $0.constraintProposals.indices.contains(index) { captured = $0.constraintProposals[index]; $0.constraintProposals[index].applied = true } }
        guard let prop = captured else { return }
        app.panel = .model
        pendingNotes.append("[The analyst staged reference constraints \(prop.spec) (a-value \(String(format: "%g", prop.aValue))).]")
    }

    func applyOpening(messageID: UUID, index: Int, path: String, _ app: AppModel) {
        guard FileManager.default.fileExists(atPath: path) else {
            editMessage(messageID) { if $0.openings.indices.contains(index) { $0.openings[index].openError = app.language.text("File not found: \(path)", "未找到文件：\(path)") } }; return
        }
        editMessage(messageID) { if $0.openings.indices.contains(index) { $0.openings[index].applied = true; $0.openings[index].openError = nil } }
        pendingNotes.append("[The analyst opened \((path as NSString).lastPathComponent) on screen.]")
        openFile(path, app)
    }

    static let openableExtensions: Set<String> = ["json", "joblib", "csv", "tsv", "xlsx", "xls", "parquet", "feather"]
    func openFile(_ path: String, _ app: AppModel) {
        guard FileManager.default.fileExists(atPath: path) else { error = app.language.text("File not found: \(path)", "文件不存在：\(path)"); return }
        switch (path as NSString).pathExtension.lowercased() {
        case "json": Task { await app.loadSession(from: path) }
        case "joblib": app.chooseRun(path); app.panel = .pdp
        case "csv", "tsv": Task { await app.readResult(path) }; app.panel = .normalise
        case "xlsx", "xls", "parquet", "feather": Task { await app.load(path: path) }; app.panel = .data
        default: revealInFinder(path)
        }
    }

    func recordSaveReceipt(messageID: UUID, index: Int, folder: String, writtenCount: Int, note: String, automatic: Bool = false, app: AppModel) {
        editMessage(messageID) { m in
            guard m.saves.indices.contains(index) else { return }
            m.saves[index].applied = true; m.saves[index].isSaving = false; m.saves[index].saveError = nil
            m.saves[index].savedNote = note; m.saves[index].savedFolder = folder
        }
        pendingNotes.append(app.language.text("[\(automatic ? "Automatically" : "The analyst") saved \(writtenCount) file(s) into \(folder).]",
                                              "[\(automatic ? "已自动" : "分析者")保存了 \(writtenCount) 个文件到 \(folder)。]"))
        transcriptRevision &+= 1
    }

    func retryAutoSave(messageID: UUID, index: Int, _ app: AppModel) {
        guard let m = messages.first(where: { $0.id == messageID }), m.saves.indices.contains(index), !m.saves[index].autoFolder.isEmpty else { return }
        let save = m.saves[index]
        Task { await performAutoSave(messageID: messageID, index: index, save: save, folder: save.autoFolder, app: app) }
    }

    func makeFitActive(_ fit: AssistantFit, _ app: AppModel) {
        ownRun = fit; seenChanges = app.resultsChanges; let short = (fit.path as NSString).lastPathComponent
        if fit.isRunArchive {
            app.chooseRun(fit.path); app.panel = .pdp
            pendingNotes.append(app.language.text("[The analyst made \(short) the run archive the steps read.]", "[分析者已将 \(short) 设为各步骤读取的运行档案。]"))
        } else {
            openFile(fit.path, app)
            pendingNotes.append(app.language.text("[The analyst showed \(short) on screen.]", "[分析者在窗口中显示了 \(short)。]"))
        }
    }

    func updateSaveFolder(_ folder: String, _ app: AppModel) {
        saveFolder = folder.trimmingCharacters(in: .whitespacesAndNewlines); saveSettings(app, ["save_folder": .string(saveFolder)])
    }
    func appendSystemNote(_ text: String) {
        if let last = messages.indices.last, messages[last].role == .assistant { messages[last].notes.append(text) }
        else { messages.append(ChatMessage(role: .divider, text: text)) }
        transcriptRevision &+= 1
    }

    // MARK: - Session & push-driven streaming turn

    private func rpc(_ app: AppModel, _ method: String, _ params: [String: JSONValue] = [:], timeout: TimeInterval = 300) async throws -> JSONValue {
        guard let client = app.client else { throw BridgeError.notStarted }
        return try await client.call(method, params, timeout: timeout)
    }
    private func rpcDecoded<T: Decodable>(_ app: AppModel, _ method: String, _ params: [String: JSONValue] = [:], as type: T.Type) async throws -> T {
        try (try await rpc(app, method, params)).decoded(type)
    }

    private func context(_ app: AppModel) -> JSONValue {
        let table: [String: JSONValue] = app.table.map {
            ["name": .string(($0.source as NSString).lastPathComponent), "path": .string(app.tablePath ?? $0.source),
             "rows": .int($0.rows), "columns": .array($0.columns.map { .string($0) })]
        } ?? [:]
        var ctx: [String: JSONValue] = ["table": .object(table), "target": .string(app.target),
                                        "predictors": .array(app.predictorList.map { .string($0) }),
                                        "backend": .string(app.backend), "ui_lang": .string(app.language.rawValue)]
        if let p = app.tablePath { ctx["data"] = .string(p) }
        if let r = app.runArchive { ctx["run"] = .string(r) }
        if let res = app.normalisedPath { ctx["results"] = .string(res) }
        if let pan = app.panel { ctx["panel"] = .string(pan.rawValue) }
        if let t = app.table {
            let span = t.start.flatMap { s in t.end.map { ", \(s) → \($0)" } } ?? ""
            ctx["dataset_summary"] = .string("\(t.rows) rows, \(t.columns.count) columns\(span)")
        }
        if let res = resultsRead(app) { ctx["results_summary"] = .string(app.language.text("normalised results ", "归一化结果 ") + (res as NSString).lastPathComponent) }
        if let job = app.job, !job.isFinished { ctx["active_jobs"] = .array([.object(["id": .string(job.id), "kind": .string(job.label.isEmpty ? job.state : job.label)])]) }
        if let scan = app.currentResultPath, app.decompositionPath == scan { ctx["scan_summary"] = .string((scan as NSString).lastPathComponent) }
        return .object(ctx)
    }

    private func ensureSession(_ app: AppModel) async throws -> String {
        lastApp = app
        if let id = sessionID, lastClient === app.client { return id }
        sessionID = nil
        guard let p = provider else { throw BridgeError.failed(app.language.text("No provider selected.", "未选择智能体或模型提供方。")) }
        persistCurrentSelection(app); persistProviderConnection(app)
        var params: [String: JSONValue] = ["provider": .string(p.id), "model": .string(model), "effort": .string(effort),
                                           "context": context(app), "auto": .bool(auto), "arbiter": .bool(arbiter)]
        if p.isServer { if !apiKey.isEmpty { params["api_key"] = .string(apiKey) }; if !baseURL.isEmpty { params["base_url"] = .string(baseURL) } }
        if let seeds = pendingSeedHistory, !seeds.isEmpty { params["history"] = .array(seeds.map { .object($0) }) }
        let started = try await rpcDecoded(app, "assistant_start", params, as: SessionStart.self)
        pendingSeedHistory = nil
        if Task.isCancelled || cancelBeforeStart {
            cancelBeforeStart = false
            Task { [weak self] in _ = try? await self?.rpc(app, "assistant_close", ["session_id": .string(started.sessionID)]) }
            throw CancellationError()
        }
        lastClient = app.client; sessionID = started.sessionID; setMode(app)
        return started.sessionID
    }

    func send(_ app: AppModel, _ text: String, typed: Bool = true) {
        let rawPrompt = text.trimmingCharacters(in: .whitespacesAndNewlines), attachments = typed ? pendingAttachments : []
        let prompt = rawPrompt.isEmpty && !attachments.isEmpty ? app.language.text("Please inspect the attached item(s).", "请查看并分析所附内容。") : rawPrompt
        guard !prompt.isEmpty, !sending else { return }
        error = nil; modelSuggestion = nil; cancelBeforeStart = false
        if typed { pendingAttachments = []; if !rawPrompt.isEmpty { recordTyped(rawPrompt, app) } }
        lookAtResults(app)
        var userMsg = ChatMessage(role: .user, text: prompt); userMsg.attachments = attachments
        messages.append(userMsg); messages.append(ChatMessage(role: .assistant)); transcriptRevision &+= 1
        let notes = pendingNotes; pendingNotes = []
        sending = true; turnStartedAt = Date(); currentActivity = app.language.text("Thinking…", "思考中…")
        pollTask = Task { await self.run(app, prompt, notes: notes, attachments: attachments) }
    }

    private func run(_ app: AppModel, _ prompt: String, notes: [String], attachments: [AssistantAttachment] = []) async {
        var sentOK = false
        do {
            let id = try await ensureSession(app)
            var params: [String: JSONValue] = ["session_id": .string(id), "text": .string(prompt), "context": context(app)]
            if !notes.isEmpty { params["notes"] = .array(notes.map { .string($0) }) }
            if !attachments.isEmpty {
                params["attachments"] = .array(attachments.map { a in
                    var o: [String: JSONValue] = ["kind": .string(a.kind.rawValue), "name": .string(a.name)]
                    if let p = a.path { o["path"] = .string(p) }; if let mt = a.mediaType { o["media_type"] = .string(mt) }; if let du = a.dataURL { o["data_url"] = .string(du) }
                    return .object(o)
                })
            }
            _ = try await rpc(app, "assistant_send", params); sentOK = true
            while !Task.isCancelled {
                let poll = try await rpcDecoded(app, "assistant_poll", ["session_id": .string(id)], as: AssistantPoll.self)
                if !poll.events.isEmpty { apply(poll.events, app) }
                if !poll.active { break }
                await waitForPushOrFallback(nanoseconds: 1_200_000_000)
            }
        } catch {
            if !Task.isCancelled {
                self.error = msg(error)
                if !sentOK, let last = messages.indices.last, messages[last].role == .assistant, messages[last].text.isEmpty, messages[last].stepItems.isEmpty { messages.remove(at: last) }
            }
        }
        if !Task.isCancelled { settleLastReply(markInterrupted: false); sending = false; currentActivity = ""; turnStartedAt = nil; transcriptRevision &+= 1; saveCurrentSession(app) }
    }

    private func settleLastReply(markInterrupted: Bool) {
        guard let last = messages.indices.last, messages[last].role == .assistant else { return }
        let (clean, next) = AssistantNextSuggestion.split(messages[last].rawText)
        messages[last].text = clean; if let next, !markInterrupted { modelSuggestion = next }
        if markInterrupted { messages[last].interrupted = true }
        let now = Date()
        for i in messages[last].stepItems.indices where !messages[last].stepItems[i].completed {
            messages[last].stepItems[i].completed = true; if messages[last].stepItems[i].finishedAt == nil { messages[last].stepItems[i].finishedAt = now }
        }
    }

    private func msg(_ error: Error) -> String { (error as? LocalizedError)?.errorDescription ?? error.localizedDescription }

    func apply(_ events: [AssistantEvent], _ app: AppModel) {
        guard !messages.isEmpty else { return }
        let last = messages.count - 1, msgID = messages[last].id, L = app.language
        for e in events {
            switch e.type {
            case "text":
                messages[last].rawText += e.text ?? ""
                messages[last].text = AssistantNextSuggestion.withoutPartial(messages[last].rawText); currentActivity = L.text("Writing…", "生成回答中…")
            case "reasoning":
                if let r = e.text?.trimmingCharacters(in: .whitespacesAndNewlines), !r.isEmpty {
                    messages[last].reasoning += (messages[last].reasoning.isEmpty ? "" : "\n\n") + r; currentActivity = L.text("Reasoning…", "深度推理中…")
                }
            case "reasoning_delta":
                if let r = e.text, !r.isEmpty { messages[last].reasoning += r; currentActivity = L.text("Reasoning…", "深度推理中…") }
            case "figure":
                let fig = AssistantFigure(kind: e.kind ?? "figure", title: e.title ?? e.kind ?? L.text("Figure", "图像"), dataURL: e.dataURL ?? "", path: e.path)
                if !fig.dataURL.isEmpty || fig.path?.isEmpty == false { messages[last].figures.append(fig) }
            case "step":
                if let n = e.name { messages[last].stepItems.append(AssistantStep(id: e.id ?? UUID().uuidString, name: n, args: e.args ?? "", startedAt: Date())); currentActivity = "\(n)…" }
            case "tool_result":
                if let idx = messages[last].stepItems.firstIndex(where: { s in (e.id?.isEmpty == false) ? s.id == e.id : (!s.completed && s.name == (e.name ?? "")) }) {
                    messages[last].stepItems[idx].output = e.text ?? ""; messages[last].stepItems[idx].progress = ""
                    messages[last].stepItems[idx].isError = e.error == true; messages[last].stepItems[idx].completed = true; messages[last].stepItems[idx].finishedAt = Date()
                }
                currentActivity = L.text("Thinking…", "思考中…")
            case "progress":
                if let line = e.text?.trimmingCharacters(in: .whitespacesAndNewlines), !line.isEmpty {
                    currentActivity = line; if let idx = messages[last].stepItems.lastIndex(where: { !$0.completed }) { messages[last].stepItems[idx].progress = line }
                }
            case "note":
                if let t = e.text?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty { messages[last].notes.append(t); currentActivity = t }
            case "usage": usageIn += e.input ?? 0; usageOut += e.output ?? 0
            case "suggestion": if let t = e.text, !t.isEmpty { modelSuggestion = t }
            case "claim_audit":
                if let st = e.status, let chk = e.checked, chk > 0 {
                    messages[last].claimAudit = AssistantClaimAudit(status: st, checked: chk, matched: e.matched ?? chk, flagged: e.flagged ?? [], summary: e.summary ?? "")
                }
            case "results":
                if let path = e.results ?? e.bundle, !path.isEmpty { let fit = AssistantFit(path: path, kind: e.kind, summary: path, derivedFrom: e.derivedFrom); take(fit, app); messages[last].fits.append(fit) }
            case "proposal":
                let preds = e.predictors ?? [], idx = messages[last].proposals.count
                let p = AssistantProposal(factors: e.factors ?? preds.count, target: e.target ?? "", predictors: preds, confidence: e.confidence ?? "",
                                          reasons: e.reasons ?? "", changeIf: e.changeIf ?? "", bend: e.bend, bendSummary: e.bendSummary, carriedOut: e.carriedOut == true)
                messages[last].proposals.append(p); if p.carriedOut { applyProposal(messageID: msgID, index: idx, app, train: false) }
            case "names":
                if let names = e.names, !names.isEmpty {
                    messages[last].namesProposals.append(AssistantNamesProposal(names: names, reasons: e.reasons ?? "", results: e.results ?? resultsRead(app) ?? "", adjudication: e.adjudication ?? [], carriedOut: e.carriedOut == true))
                }
            case "interpretation":
                if let body = e.text, !body.isEmpty {
                    messages[last].interpretations.append(AssistantInterpretationProposal(text: body, reasons: e.reasons ?? "", lang: e.lang ?? app.language.rawValue, results: e.results ?? resultsRead(app) ?? "", carriedOut: e.carriedOut == true))
                }
            case "constraints":
                if let profiles = e.profiles, !profiles.isEmpty {
                    messages[last].constraintProposals.append(AssistantConstraintsProposal(profiles: profiles, aValue: e.aValue ?? 0.2, spec: e.spec ?? "", summary: e.summary ?? "", reasons: e.reasons ?? "", results: e.results ?? resultsRead(app) ?? ""))
                }
            case "open":
                if let path = e.path, !path.isEmpty {
                    let opening = AssistantOpening(path: path, reasons: e.reasons ?? "", carriedOut: e.carriedOut == true)
                    messages[last].openings.append(opening); if opening.carriedOut { openFile(path, app) }
                }
            case "save":
                if let items = e.items, !items.isEmpty {
                    let carried = e.carriedOut == true, autoFolder = e.autoFolder ?? "", idx = messages[last].saves.count
                    let item = AssistantSave(items: items, reasons: e.reasons ?? "", results: e.results ?? "", carriedOut: carried, autoFolder: autoFolder, isSaving: carried && !autoFolder.isEmpty)
                    messages[last].saves.append(item)
                    if carried, !autoFolder.isEmpty { Task { await performAutoSave(messageID: msgID, index: idx, save: item, folder: autoFolder, app: app) } }
                }
            case "error":
                messages[last].failed = true; messages[last].rawText += (messages[last].rawText.isEmpty ? "" : "\n") + (e.text ?? L.text("Error", "错误"))
                messages[last].text = AssistantNextSuggestion.withoutPartial(messages[last].rawText)
            case "done": settleLastReply(markInterrupted: false)
            default: break
            }
        }
        transcriptRevision &+= 1
    }

    private func performAutoSave(messageID: UUID, index: Int, save: AssistantSave, folder: String, app: AppModel) async {
        do {
            let written = try await saveItems(save, folder: folder, app: app)
            let names = written.map { ($0 as NSString).lastPathComponent }
            let note = names.isEmpty ? app.language.text("Saved to \(folder).", "已保存到 \(folder)。")
                : app.language.text("Saved to \(folder): " + names.joined(separator: ", ") + ".", "已保存到 \(folder)：" + names.joined(separator: "、") + "。")
            recordSaveReceipt(messageID: messageID, index: index, folder: folder, writtenCount: written.count, note: note, automatic: true, app: app)
        } catch {
            editMessage(messageID) { guard $0.saves.indices.contains(index) else { return }; $0.saves[index].isSaving = false; $0.saves[index].saveError = msg(error); transcriptRevision &+= 1 }
        }
    }

    func saveItems(_ save: AssistantSave, folder: String, app: AppModel) async throws -> [String] {
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        return (try await rpc(app, "assistant_save_items", [
            "folder": .string(folder), "items": .array(save.items.map { .string($0) }),
            "data_path": .string(app.tablePath ?? ""), "results_path": .string(save.results), "lang": .string(app.language.rawValue),
        ], timeout: 900)).strs("written")
    }
}

extension AssistantProvider { var isLocal: Bool { kind == "local" } }
extension AppModel {
    var resultsChanges: Int {
        var h = Hasher(); h.combine(tablePath); h.combine(normalisedPath); h.combine(runArchive); h.combine(decompositionPath)
        return h.finalize() & 0x7fff_ffff
    }
}

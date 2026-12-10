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
    var auto: Bool = false
    var hasKey: [String: Bool] = [:]

    enum CodingKeys: String, CodingKey {
        case effort, typed, address, servers, auto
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
        auto = try c.decodeIfPresent(Bool.self, forKey: .auto) ?? false
        hasKey = try c.decodeIfPresent([String: Bool].self, forKey: .hasKey) ?? [:]
    }
}

private struct SessionStart: Decodable, Sendable {
    let sessionID: String
    enum CodingKeys: String, CodingKey { case sessionID = "session_id" }
}

/// Per-factor adjudication against marker rules and source-profile libraries, where a
/// backend's naming tool offers one.
struct AssistantNameAdjudication: Decodable, Equatable, Sendable {
    let index: Int
    let name: String
    let basis: String
    let starred: Bool
}

/// One flagged quantitative claim from the turn's anti-hallucination verifier.
struct AssistantClaimFlag: Codable, Equatable, Sendable, Identifiable {
    var id: String { "\(metric)=\(claimed)" }
    let metric: String
    let claimed: String
    var reason: String = ""
}

/// Turn-level anti-hallucination numeric verification summary (`claim_audit` event).
struct AssistantClaimAudit: Codable, Equatable, Sendable {
    let status: String          // "verified" | "warning" | "unverified"
    let checked: Int
    let matched: Int
    var flagged: [AssistantClaimFlag] = []
    var summary: String = ""
}

/// One streamed event from a turn: assistant text and reasoning (whole or in chunks),
/// a tool call or its result, live progress on a job it waits for, a figure it drew,
/// token usage, a `<!-- next: ... -->` prompt suggestion, a result or run a tool left,
/// a recommended set-up, naming/interpretation/constraint proposals, an open/save
/// offer, the end of the turn, or a failure.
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
    // Progress, figures, factor naming, interpretation & constraint proposals.
    var jobID: String? = nil
    var title: String? = nil
    var dataURL: String? = nil
    var names: [String]? = nil
    var adjudication: [AssistantNameAdjudication]? = nil
    var lang: String? = nil
    var profiles: [String]? = nil
    var aValue: Double? = nil
    var spec: String? = nil
    var summary: String? = nil
    // Anti-hallucination numeric audit fields (`claim_audit`)
    var status: String? = nil
    var checked: Int? = nil
    var matched: Int? = nil
    var flagged: [AssistantClaimFlag]? = nil

    enum CodingKeys: String, CodingKey {
        case id, type, text, name, args, error, input, output
        case results, kind, bundle, example, data
        case derivedFrom = "derived_from"
        case factors, target, predictors, confidence, reasons, bend
        case changeIf = "change_if"
        case bendSummary = "bend_summary"
        case carriedOut = "carried_out"
        case path, items, names, adjudication, lang, profiles, spec, summary, title
        case autoFolder = "auto_folder"
        case jobID = "job_id"
        case dataURL = "data_url"
        case aValue = "a_value"
        case status, checked, matched, flagged
    }
}

/// One tool call in an assistant turn, with its compact arguments and expandable output.
struct AssistantStep: Identifiable, Equatable, Sendable {
    let id: String
    let name: String
    var args: String = ""
    var output: String = ""
    /// The latest live line a job this step waits for has printed.
    var progress: String = ""
    var isError = false
    var completed = false
    var startedAt: Date? = nil
    var finishedAt: Date? = nil

    init(id: String, name: String, args: String = "", output: String = "",
         isError: Bool = false, completed: Bool = false,
         startedAt: Date? = nil, finishedAt: Date? = nil) {
        self.id = id
        self.name = name
        self.args = args
        self.output = output
        self.isError = isError
        self.completed = completed
        self.startedAt = startedAt
        self.finishedAt = finishedAt
    }

    var callLine: String { args.isEmpty ? name : "\(name)(\(args))" }

    var elapsedSeconds: TimeInterval? {
        guard let start = startedAt, let end = finishedAt else { return nil }
        return max(0, end.timeIntervalSince(start))
    }
}

/// A file or image attached by the analyst in the composer for the next turn.
struct AssistantAttachment: Identifiable, Equatable, Sendable {
    enum Kind: String, Codable, Sendable { case file, image }
    let id = UUID()
    let kind: Kind
    let name: String
    var path: String? = nil
    var mediaType: String? = nil
    var dataURL: String? = nil
}

/// Built-in workflow slash commands offered in the composer when typing `/`.
struct AssistantSlashCommand: Identifiable, Equatable, Sendable {
    let id: String
    let symbol: String
    let titleEn: String
    let titleZh: String
    let promptEn: String
    let promptZh: String
    var localAction: String? = nil   // "export" or "new"

    static let all: [AssistantSlashCommand] = [
        .init(
            id: "/inspect", symbol: "tablecells",
            titleEn: "Inspect dataset", titleZh: "检查数据集",
            promptEn: "Inspect the open table's coverage, gaps, variable roles and its correlation with the target.",
            promptZh: "检查当前表格的覆盖范围、缺失、变量角色，以及各变量与目标的相关性。"
        ),
        .init(
            id: "/setup", symbol: "slider.horizontal.3",
            titleEn: "Propose a set-up", titleZh: "推荐建模设置",
            promptEn: "Inspect the table and propose a target and predictor set for the model.",
            promptZh: "查看表格并推荐目标变量与预测变量组合。"
        ),
        .init(
            id: "/train", symbol: "point.3.connected.trianglepath.dotted",
            titleEn: "Train and read the fit", titleZh: "训练并解读拟合",
            promptEn: "Train the model with this set-up, read the fit, and say what would improve it.",
            promptZh: "用当前设置训练模型，解读拟合结果，并说明如何改进。"
        ),
        .init(
            id: "/normalise", symbol: "waveform.path.ecg",
            titleEn: "Normalise the record", titleZh: "归一化整段记录",
            promptEn: "Normalise the record with this model and summarise the result.",
            promptZh: "用这个模型归一化整段记录并总结结果。"
        ),
        .init(
            id: "/diagnose", symbol: "stethoscope",
            titleEn: "One-shot full diagnosis", titleZh: "一键全面诊断",
            promptEn: "Run full_diagnosis() on the active run/table to evaluate model fit, causal-physics diagnostics (thermal mediation T->E->Y, diurnal BLH EIV leakage), and trend in one pass.",
            promptZh: "对当前运行或数据表调用 full_diagnosis()，一次性并行完成模型拟合、热力双向因果中介审计、夜间 BLH 测量误差审计与趋势检验并给出结论。"
        ),
        .init(
            id: "/mediation", symbol: "thermometer.medium",
            titleEn: "Audit thermal mediation (T→E→Y)", titleZh: "审计热力双向因果",
            promptEn: "Audit thermal bidirectional causality (T->E->Y heating/BVOC mediation) on the active dataset and recommend standard back-door (Estimand A) vs decoupled direct thermal (Estimand C).",
            promptZh: "审计当前数据集的热力双向因果中介效应（冬季供暖/夏季挥发 T→E→Y），并比较标准后门调整（估计量 A）与解耦直接热效应（估计量 C）。"
        ),
        .init(
            id: "/eiv", symbol: "cloud.fog",
            titleEn: "Audit diurnal BLH EIV leakage", titleZh: "审计夜间 BLH 测量误差",
            promptEn: "Audit diurnal reanalysis BLH errors-in-variables (nocturnal proxy leakage) on the active dataset and recommend SIMEX attenuation correction or zero-sonde latent BLH fusion.",
            promptZh: "审计再分析资料夜间 BLH 测量误差（Errors-in-Variables）与残差泄漏，并给出 SIMEX 或无探空潜变量 BLH 融合建议。"
        ),
        .init(
            id: "/decompose", symbol: "chart.bar.doc.horizontal",
            titleEn: "Decompose the signal", titleZh: "分解信号",
            promptEn: "Decompose the emission signal and summarise its components and trend.",
            promptZh: "分解排放信号，并总结各分量与趋势。"
        ),
        .init(
            id: "/publish", symbol: "shippingbox",
            titleEn: "Report & reproducible bundle", titleZh: "生成报告与可复现包",
            promptEn: "Draft publication-ready Methods and Interpretation sections, write the HTML report, and offer to save the reproducible script and .normet session bundle.",
            promptZh: "起草方法段落与结果解读，生成 HTML 报告，并打包保存可复现脚本与 .normet 会话文件。"
        ),
        .init(
            id: "/figure", symbol: "photo",
            titleEn: "Inspect figures", titleZh: "查看分析图像",
            promptEn: "Render and inspect the key figures (view_figure) and summarise what stands out.",
            promptZh: "调用 view_figure 查看关键图像，并总结值得关注的模式。"
        ),
        .init(
            id: "/jobs", symbol: "list.bullet.rectangle",
            titleEn: "Check running jobs", titleZh: "查看运行中的任务",
            promptEn: "Check the jobs panel and report the state of every running or recent job.",
            promptZh: "查看任务面板，并报告每个运行中或近期任务的进展。"
        ),
        .init(
            id: "/report", symbol: "doc.richtext",
            titleEn: "Draft report text", titleZh: "起草报告正文",
            promptEn: "Draft the methods paragraph and the result summary for the report.",
            promptZh: "为报告起草方法段落与结果摘要。"
        ),
        .init(
            id: "/export", symbol: "square.and.arrow.up",
            titleEn: "Export Markdown", titleZh: "导出为 Markdown",
            promptEn: "", promptZh: "", localAction: "export"
        ),
        .init(
            id: "/new", symbol: "square.and.pencil",
            titleEn: "New chat", titleZh: "开启新对话",
            promptEn: "", promptZh: "", localAction: "new"
        ),
    ]

    static func matching(_ draft: String) -> [AssistantSlashCommand] {
        guard draft.hasPrefix("/"), !draft.contains("\n") else { return [] }
        let token = draft.split(separator: " ", maxSplits: 1).first.map(String.init)?.lowercased() ?? "/"
        if draft.contains(" ") { return [] }
        if token == "/" { return all }
        return all.filter {
            $0.id.hasPrefix(token)
                || $0.titleEn.lowercased().contains(String(token.dropFirst()))
                || $0.titleZh.contains(String(token.dropFirst()))
        }
    }

    static func expand(_ raw: String, lang: Language) -> (localAction: String?, prompt: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") else { return (nil, trimmed) }
        let parts = trimmed.split(separator: " ", maxSplits: 1).map(String.init)
        let cmd = parts[0].lowercased()
        let rest = parts.count > 1 ? parts[1].trimmingCharacters(in: .whitespacesAndNewlines) : ""
        if cmd == "/md" || cmd == "/export" { return ("export", "") }
        if cmd == "/clear" || cmd == "/new" { return ("new", "") }
        if cmd == "/trend" {
            let base = lang == .chinese
                ? "对去气象序列执行 Mann-Kendall 与 Theil-Sen 趋势检验（含块自举置信区间）。"
                : "Run Mann-Kendall and Theil-Sen trend analysis with block-bootstrap uncertainty on the normalised series."
            return (nil, rest.isEmpty ? base : "\(base) \(rest)")
        }
        if let found = all.first(where: { $0.id == cmd }) {
            if let action = found.localAction { return (action, "") }
            let base = lang == .chinese ? found.promptZh : found.promptEn
            return (nil, rest.isEmpty ? base : "\(base) \(rest)")
        }
        return (nil, trimmed)
    }
}

/// An inline PNG figure emitted by the assistant's `view_figure` tool.
struct AssistantFigure: Codable, Equatable, Sendable, Identifiable {
    var id: String { "\(kind)|\(path ?? title)" }
    let kind: String
    let title: String
    var dataURL: String = ""
    var path: String? = nil

    enum CodingKeys: String, CodingKey {
        case kind, title, path
        case dataURL = "data_url"
    }
}

// MARK: - Saved conversation records (`~/.normet/assistant_sessions`)

struct AssistantHistorySummary: Codable, Equatable, Sendable, Identifiable {
    let id: String
    let title: String
    var createdAt: Double = 0
    var updatedAt: Double = 0
    var provider: String = ""
    var model: String = ""
    var dataset: String = ""
    var results: String = ""
    var messageCount: Int = 0
    var usageIn: Int = 0
    var usageOut: Int = 0

    enum CodingKeys: String, CodingKey {
        case id, title, provider, model, dataset, results
        case createdAt = "created_at"
        case updatedAt = "updated_at"
        case messageCount = "message_count"
        case usageIn = "usage_in"
        case usageOut = "usage_out"
    }
}

struct AssistantHistoryList: Codable, Sendable {
    let sessions: [AssistantHistorySummary]
}

struct AssistantHistoryStepDTO: Codable, Sendable {
    var name: String = ""
    var call: String = ""
    var error: Bool = false

    enum CodingKeys: String, CodingKey { case name, call, error }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        call = try c.decodeIfPresent(String.self, forKey: .call) ?? name
        error = try c.decodeIfPresent(Bool.self, forKey: .error) ?? false
    }
}

struct AssistantHistoryMessageDTO: Codable, Sendable {
    let role: String
    var text: String = ""
    var reasoning: String? = nil
    var steps: [AssistantHistoryStepDTO]? = nil
    var figures: [AssistantFigure]? = nil
    var notes: [String]? = nil

    enum CodingKeys: String, CodingKey { case role, text, reasoning, steps, figures, notes }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        role = try c.decodeIfPresent(String.self, forKey: .role) ?? "assistant"
        text = try c.decodeIfPresent(String.self, forKey: .text) ?? ""
        reasoning = try c.decodeIfPresent(String.self, forKey: .reasoning)
        steps = try c.decodeIfPresent([AssistantHistoryStepDTO].self, forKey: .steps)
        figures = try c.decodeIfPresent([AssistantFigure].self, forKey: .figures)
        notes = try c.decodeIfPresent([String].self, forKey: .notes)
    }
}

struct AssistantHistoryRecord: Codable, Sendable {
    let id: String
    var title: String = ""
    var createdAt: Double = 0
    var updatedAt: Double = 0
    var provider: String = ""
    var model: String = ""
    var dataset: String = ""
    var results: String = ""
    var usageIn: Int = 0
    var usageOut: Int = 0
    var messages: [AssistantHistoryMessageDTO] = []

    enum CodingKeys: String, CodingKey {
        case id, title, provider, model, dataset, results, messages
        case createdAt = "created_at"
        case updatedAt = "updated_at"
        case usageIn = "usage_in"
        case usageOut = "usage_out"
    }
}

struct AssistantHistoryLoadResponse: Codable, Sendable {
    let session: AssistantHistoryRecord
}

struct AssistantHistorySaveResponse: Codable, Sendable {
    let session: AssistantHistorySummary
}

struct AssistantHistoryExportResponse: Codable, Sendable {
    let markdown: String
}

struct AssistantHistoryBundleResponse: Codable, Sendable {
    let path: String
    let figures: Int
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
    /// The bend a scan context supplied, where one was; normet has no factor scan.
    let bend: Int?
    let bendSummary: String?
    let carriedOut: Bool
    var applied: Bool = false
    var appliedTarget: String? = nil
}

/// A factor-naming proposal gated behind explicit analyst confirmation unless Auto is on.
/// The plumbing accepts and displays one where a backend's naming tool emits it.
struct AssistantNamesProposal: Equatable, Sendable {
    let names: [String]
    let reasons: String
    let results: String
    let adjudication: [AssistantNameAdjudication]
    let carriedOut: Bool
    var applied: Bool = false
    var appliedPath: String? = nil
    var applyError: String? = nil
}

/// A report interpretation proposal gated behind explicit analyst confirmation.
struct AssistantInterpretationProposal: Equatable, Sendable {
    let text: String
    let reasons: String
    let lang: String
    let results: String
    let carriedOut: Bool
    var applied: Bool = false
    var applyError: String? = nil
}

/// A reference-profile constraint proposal staged into the model form on click.
struct AssistantConstraintsProposal: Equatable, Sendable {
    let profiles: [String]
    let aValue: Double
    let spec: String
    let summary: String
    let reasons: String
    let results: String
    var applied: Bool = false
}

/// A file the assistant offers to open on screen.
struct AssistantOpening: Equatable, Sendable {
    let path: String
    let reasons: String
    let carriedOut: Bool
    var applied: Bool = false
    var openError: String? = nil
}

/// Files the assistant offers to save into a folder the analyst picks.
struct AssistantSave: Equatable, Sendable {
    let items: [String]
    let reasons: String
    let results: String
    var carriedOut: Bool = false
    var autoFolder: String = ""
    var applied: Bool = false
    var isSaving: Bool = false
    var savedNote: String? = nil
    var saveError: String? = nil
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
    private static let nextRegex = try! NSRegularExpression(
        pattern: #"\s*<!--\s*next:\s*(.*?)\s*-->\s*"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators])

    static func split(_ raw: String) -> (clean: String, next: String?) {
        guard !raw.isEmpty else { return (raw, nil) }
        let ns = raw as NSString
        let full = NSRange(location: 0, length: ns.length)
        let matches = nextRegex.matches(in: raw, range: full)
        guard let last = matches.last, last.numberOfRanges > 1 else { return (raw, nil) }
        let captured = ns.substring(with: last.range(at: 1))
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        let cleaned = nextRegex.stringByReplacingMatches(in: raw, range: full, withTemplate: "\n")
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

// MARK: - Transcript

/// One turn or divider shown in the conversation transcript.
struct ChatMessage: Identifiable, Equatable, Sendable {
    enum Role: Equatable, Sendable { case user, assistant, divider }
    let id = UUID()
    let role: Role
    var text: String = ""
    var rawText: String = ""
    /// The older one-shot answer's step names, kept for the legacy `ask_stream` path.
    var steps: [String] = []
    /// Internal reasoning / thinking chunks (displayed collapsed).
    var reasoning: String = ""
    var stepItems: [AssistantStep] = []
    var notes: [String] = []
    var failed = false
    var interrupted = false
    var attachments: [AssistantAttachment] = []
    var figures: [AssistantFigure] = []
    var fits: [AssistantFit] = []
    var proposals: [AssistantProposal] = []
    var namesProposals: [AssistantNamesProposal] = []
    var interpretations: [AssistantInterpretationProposal] = []
    var constraintProposals: [AssistantConstraintsProposal] = []
    var openings: [AssistantOpening] = []
    var saves: [AssistantSave] = []
    var claimAudit: AssistantClaimAudit? = nil

    init(role: Role, text: String = "") {
        self.role = role
        self.text = text
        self.rawText = text
    }

    /// Every searchable text segment in this message (for `⌘F` coverage).
    var searchableText: String {
        var chunks: [String] = [text, reasoning]
        for s in stepItems { chunks.append(s.callLine); chunks.append(s.output); chunks.append(s.progress) }
        chunks.append(contentsOf: notes)
        for p in proposals {
            chunks.append(p.target); chunks.append(p.predictors.joined(separator: " "))
            chunks.append(p.reasons); chunks.append(p.changeIf)
            if let bs = p.bendSummary { chunks.append(bs) }
        }
        for np in namesProposals {
            chunks.append(np.names.joined(separator: " ")); chunks.append(np.reasons)
        }
        for ip in interpretations { chunks.append(ip.text); chunks.append(ip.reasons) }
        for cp in constraintProposals {
            chunks.append(cp.spec); chunks.append(cp.summary); chunks.append(cp.reasons)
        }
        for o in openings { chunks.append(o.path); chunks.append(o.reasons) }
        for sv in saves {
            chunks.append(sv.reasons)
            if let note = sv.savedNote { chunks.append(note) }
        }
        for f in figures { chunks.append(f.title); chunks.append(f.kind) }
        for f in fits { chunks.append(f.path) }
        return chunks.joined(separator: "\n")
    }

    /// Plain-text representation for `Copy message` / `Copy conversation`.
    var transcriptEntry: String {
        if role == .divider { return "— \(text) —" }
        if role == .user { return "› " + text }
        var parts: [String] = []
        for s in stepItems {
            var line = "● " + s.callLine
            if s.isError && !s.output.isEmpty {
                line += "\n⎿ " + String(s.output.prefix(400))
            }
            parts.append(line)
        }
        for p in proposals {
            parts.append("Recommended setup: target \(p.target); predictors "
                         + p.predictors.joined(separator: ", "))
            if !p.reasons.isEmpty { parts.append(p.reasons) }
            if !p.changeIf.isEmpty { parts.append("What would change this call: \(p.changeIf)") }
        }
        for np in namesProposals {
            parts.append("Proposed factor names: " + np.names.joined(separator: ", "))
        }
        for cp in constraintProposals {
            parts.append("Proposed constraints: \(cp.spec) (a-value \(cp.aValue))")
        }
        for ip in interpretations {
            parts.append("Proposed interpretation:\n\(ip.text)")
        }
        for o in openings { parts.append("Open: \(o.path)") }
        for sv in saves { parts.append("Save: " + sv.items.joined(separator: ", ")) }
        for f in figures { parts.append("[Figure: \(f.title)]") }
        for f in fits { parts.append("Results: \(f.path)") }
        for n in notes where !n.isEmpty { parts.append("· " + n) }
        let body = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !body.isEmpty { parts.append("Normet:\n" + body) }
        return parts.joined(separator: "\n")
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
    var auto = false
    var arbiter = false

    /// Draft text lives on the model so closing and reopening the inspector never discards it.
    var draft: String = ""
    /// Files or pasted images staged in the composer for the next turn.
    var pendingAttachments: [AssistantAttachment] = []
    /// Monotonic counters so palette/menu commands can focus the composer or open history.
    var composerFocusRequest: Int = 0
    var openHistoryRequest: Int = 0
    var messages: [ChatMessage] = []
    var sending = false
    var error: String?

    /// Bumped whenever any part of the latest message grows, so scroll-stickiness catches
    /// streaming text, reasoning, steps, notes and cards alike.
    var transcriptRevision: Int = 0

    var currentActivity: String = ""
    var turnStartedAt: Date?
    var usageIn: Int = 0
    var usageOut: Int = 0
    var modelSuggestion: String?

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
    /// `(tableKey, providerID)` pairs approved for sending summary readings this launch.
    var consentedPairs: Set<String> = []

    var pendingNotes: [String] = []
    var catalogue: AssistantModelList?
    var readingModels = false
    var readingProviders = false
    var archiveID: String = ChatModel.makeArchiveID()
    var savedSessions: [AssistantHistorySummary] = []
    var loadingHistory = false

    private var sessionID: String?
    private var lastClient: BridgeClient?
    private var pollTask: Task<Void, Never>?
    private var loadModelsGeneration = 0
    private var settingsSaveQueue: Task<Void, Never>?
    private var cancelBeforeStart = false
    private var pushWaiters: [CheckedContinuation<Void, Never>] = []
    private var pendingPushSignal = false
    private var pendingSeedHistory: [[String: JSONValue]]? = nil
    private var ownRun: AssistantFit?
    private var seenChanges = 0

    /// The app the session was started on, kept so a reset can close it there.
    @ObservationIgnored private weak var lastApp: AppModel?

    static func makeArchiveID() -> String {
        String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12)).lowercased()
    }

    /// What the model picker offers: what a provider serves now, else its own list.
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

    // MARK: - Data consent

    private var consentPair: String? {
        guard let table = lastApp?.table, let p = provider else { return nil }
        return "\((table.source as NSString).lastPathComponent)|\(p.id)"
    }

    /// True if sending summary readings of the open table needs a one-time consent
    /// dialog (skipped for a local server or when no table is open).
    func needsDataConsent(_ app: AppModel) -> Bool {
        guard app.table != nil, let p = provider, !p.isLocal else { return false }
        let key = "\((app.table?.source as NSString?)?.lastPathComponent ?? "")|\(p.id)"
        return !consentedPairs.contains(key)
    }

    func grantDataConsent(_ app: AppModel) {
        guard app.table != nil, let p = provider else { return }
        let key = "\((app.table?.source as NSString?)?.lastPathComponent ?? "")|\(p.id)"
        consentedPairs.insert(key)
    }

    func revokeDataConsent(_ app: AppModel) {
        guard app.table != nil, let p = provider else { return }
        let key = "\((app.table?.source as NSString?)?.lastPathComponent ?? "")|\(p.id)"
        consentedPairs.remove(key)
    }

    func hasDataConsent(_ app: AppModel) -> Bool {
        guard app.table != nil, let p = provider else { return false }
        let key = "\((app.table?.source as NSString?)?.lastPathComponent ?? "")|\(p.id)"
        return consentedPairs.contains(key)
    }

    func consentHostDescription(_ app: AppModel) -> String {
        guard let p = provider else { return "" }
        switch p.id {
        case "claude-code":
            return app.language.text("Anthropic, through Claude Code and your sign-in",
                                      "Anthropic（通过 Claude Code 及你的账号）")
        case "codex":
            return app.language.text("OpenAI, through Codex and your ChatGPT sign-in",
                                      "OpenAI（通过 Codex 及你的账号）")
        case "copilot":
            return app.language.text("GitHub, through Copilot CLI and your sign-in",
                                      "GitHub（通过 Copilot CLI 及你的账号）")
        case "agy":
            return app.language.text("Google, through agy and your subscription",
                                      "Google（通过 agy 及你的订阅）")
        default:
            if p.isForwarded {
                return app.language.text("\(p.id), your job on that cluster through hpc-agent's tunnel",
                                         "\(p.id)（通过 hpc-agent 隧道连接的集群作业）")
            }
            let addr = baseURL.isEmpty ? (p.savedAddress ?? p.address ?? p.id) : baseURL
            return URL(string: addr)?.host ?? addr
        }
    }

    // MARK: - Push event wake-up

    /// Called by `AppModel` when the bridge pushes `{"event": "assistant", ...}`.
    func notifyPushEvent(sessionID pushedID: String?) {
        guard pushedID == nil || pushedID == sessionID else { return }
        if pushWaiters.isEmpty {
            pendingPushSignal = true
        } else {
            let waiters = pushWaiters
            pushWaiters.removeAll()
            for w in waiters { w.resume() }
        }
    }

    private func resumePushWaiters() {
        let waiters = pushWaiters
        pushWaiters.removeAll()
        for w in waiters { w.resume() }
    }

    private func waitForPushOrFallback(nanoseconds: UInt64) async {
        if pendingPushSignal {
            pendingPushSignal = false
            return
        }
        let watchdog = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: nanoseconds)
            guard !Task.isCancelled else { return }
            self?.resumePushWaiters()
        }
        await withTaskCancellationHandler {
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                if self.pendingPushSignal {
                    self.pendingPushSignal = false
                    cont.resume()
                } else {
                    self.pushWaiters.append(cont)
                }
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.resumePushWaiters() }
        }
        watchdog.cancel()
    }

    /// Called when the bridge process is replaced: the next turn opens a fresh session.
    func invalidateSessionForEngineRestart() {
        pollTask?.cancel()
        pollTask = nil
        resumePushWaiters()
        sessionID = nil
        lastClient = nil
        if sending {
            sending = false
            currentActivity = ""
            turnStartedAt = nil
            settleLastReply(markInterrupted: true)
        }
    }

    // MARK: - Prompt history & next-step suggestions

    /// Up / Down history navigation, shell style.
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
    /// offer first, else the workflow's next step.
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
            return app.language.text("Normalise the record with this model and summarise it.",
                                     "用这个模型归一化整段记录并总结结果。")
        }
        return app.language.text("Decompose the emission signal and summarise the trend.",
                                 "分解排放信号并总结趋势。")
    }

    /// Curated workflow-stage welcome cards (distinct from the composer's Tab ghost line).
    func welcomePrompts(_ app: AppModel) -> [String] {
        if app.table == nil {
            return [
                app.language.text("What data do I need to train a model?",
                                  "训练模型需要哪些数据？"),
                app.language.text("Summarize what the current workspace holds.",
                                  "总结当前工作区已有哪些内容。"),
                app.language.text("How do I choose a target and predictors?",
                                  "我该如何选择目标变量与预测变量？"),
            ]
        }
        if app.target.isEmpty {
            return [
                app.language.text("Inspect the table and propose a target and predictors.",
                                  "查看表格并推荐目标与预测变量。"),
                app.language.text("Which meteorological covariates should I use?",
                                  "应该选哪些气象协变量？"),
                app.language.text("Summarize the table's coverage and gaps.",
                                  "总结表格的覆盖范围与缺失情况。"),
            ]
        }
        if app.trained == nil {
            return [
                app.language.text("Train the model with this set-up and read the fit.",
                                  "用这套设置训练模型并解读拟合结果。"),
                app.language.text("Which predictors carry most of the signal?",
                                  "哪些预测变量贡献了主要信号？"),
                app.language.text("Say what would improve this fit.",
                                  "说明如何改进当前拟合。"),
            ]
        }
        return [
            app.language.text("Read the fit and say what would improve it.",
                              "解读拟合结果并说明如何改进。"),
            app.language.text("Normalise the record with this model.",
                              "用这个模型归一化整段记录。"),
            app.language.text("Decompose the emission signal and summarize the trend.",
                              "分解排放信号并总结趋势。"),
        ]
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
        if !sending { auto = s.auto }
    }

    /// A saved session's provider choice, applied where the provider is already known.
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

    /// Serialised settings save so concurrent updates never race.
    func saveSettings(_ app: AppModel, _ params: [String: JSONValue]) {
        let previous = settingsSaveQueue
        settingsSaveQueue = Task { [weak self] in
            await previous?.value
            guard let self else { return }
            if let reply = try? await self.rpc(app, "assistant_save_settings", params),
               let updated = try? reply.decoded(AssistantSettingsPayload.self) {
                self.applySettingsPayload(updated)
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

    func persistProviderConnection(_ app: AppModel, clearKey: Bool = false) {
        guard let p = provider, p.isServer else { return }
        var payload: [String: JSONValue] = ["provider": .string(p.id)]
        if !p.isForwarded {
            payload["base_url"] = .string(baseURL)
        }
        if clearKey {
            apiKey = ""
            payload["clear_api_key"] = .bool(true)
        } else {
            let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmedKey.isEmpty {
                payload["api_key"] = .string(trimmedKey)
            }
        }
        saveSettings(app, payload)
    }

    /// Add or change a custom OpenAI-compatible server.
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

    /// Read the agents and their models, restoring the last provider/model/effort.
    func loadProviders(_ app: AppModel, fresh: Bool = false) async {
        guard app.isConnected else { return }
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
                if !sending { restoreInitialProvider(selected: list.selected) }
                return
            }
            guard let updated = providers.first(where: { $0.id == chosen.id }) else {
                if !sending { select(providers.first) }
                return
            }
            provider = updated
            if !sending {
                let validModels = updated.isServer ? modelChoices.map(\.name)
                    : updated.models.map(\.name)
                if !validModels.isEmpty, !validModels.contains(model) {
                    model = validModels.first ?? ""
                    onModelChange()
                }
            }
        } catch { self.error = msg(error) }
    }

    private func restoreInitialProvider(selected: String) {
        let spec = savedModelSpec.isEmpty ? selected : savedModelSpec
        if !spec.isEmpty, let (match, wanted) = matchingProvider(spec) {
            select(match, preferredModel: wanted)
            return
        }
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
    /// colon of its own ("cli:claude-code"), so match the longest known id prefix.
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

    func select(_ p: AssistantProvider?, preferredModel: String = "",
                app: AppModel? = nil, announceSwitch: Bool = true) {
        let changed = provider?.id != p?.id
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
        if changed {
            resetSession(dividerLabel: (announceSwitch && !messages.isEmpty)
                ? switchLabel(app: app) : nil)
        }
    }

    private func switchLabel(app: AppModel?) -> String {
        let name = [provider?.label, model.isEmpty ? nil : model].compactMap { $0 }
            .joined(separator: " · ")
        if let app {
            return app.language.text("New session with \(name)", "已切换至新会话：\(name)")
        }
        return "New session with \(name)"
    }

    private func preferredEffort(for provider: AssistantProvider, choices: [String]) -> String {
        guard !choices.isEmpty else { return "" }
        let wanted = provider.isCLI ? savedEffortCLI : savedEffortAPI
        if choices.contains(wanted) { return wanted }
        return choices.first ?? ""
    }

    /// Read what the provider serves now, guarding against stale responses when the
    /// analyst switches providers quickly.
    func loadModels(_ app: AppModel) async {
        guard let p = provider, p.isServer else { catalogue = nil; return }
        loadModelsGeneration &+= 1
        let gen = loadModelsGeneration
        readingModels = true
        defer { if gen == loadModelsGeneration { readingModels = false } }
        var params: [String: JSONValue] = ["provider": .string(p.id)]
        if !baseURL.isEmpty { params["base_url"] = .string(baseURL) }
        if !apiKey.isEmpty { params["api_key"] = .string(apiKey) }
        do {
            let reply = try await rpc(app, "assistant_models", params)
            var list = try reply.decoded(AssistantModelList.self)
            if list.ok == nil { list.ok = (list.error ?? "").isEmpty }
            if list.provider.isEmpty { list.provider = p.id }
            guard !Task.isCancelled, gen == loadModelsGeneration, provider?.id == p.id else {
                return
            }
            catalogue = list
            if !sending, list.ok == true {
                if !list.models.contains(where: { $0.name == model }) {
                    if let first = list.models.first(where: { $0.alive != false })
                        ?? list.models.first {
                        model = first.name
                        effort = preferredEffort(for: p, choices: pickerEfforts)
                    }
                } else if effort.isEmpty || !pickerEfforts.contains(effort) {
                    effort = preferredEffort(for: p, choices: pickerEfforts)
                }
            }
        } catch {
            guard !Task.isCancelled, gen == loadModelsGeneration, provider?.id == p.id else {
                return
            }
            catalogue = AssistantModelList(
                provider: p.id, kind: p.isForwarded ? "hpc" : "server", ok: false,
                error: msg(error), models: [])
        }
    }

    func onModelChange(app: AppModel? = nil) {
        effort = provider.map { preferredEffort(for: $0, choices: pickerEfforts) } ?? ""
        resetSession(dividerLabel: messages.isEmpty ? nil : switchLabel(app: app))
    }

    /// Ends the conversation's bridge-side session and forgets it.
    func resetSession(dividerLabel: String? = nil) {
        let wasSending = sending
        pollTask?.cancel()
        pollTask = nil
        sending = false
        currentActivity = ""
        turnStartedAt = nil
        if let id = sessionID {
            Task { [weak self] in
                guard let app = self?.lastApp, let client = self?.lastClient else { return }
                _ = try? await client.call("assistant_close", ["session_id": .string(id)])
                _ = app
            }
        }
        sessionID = nil
        ownRun = nil
        if wasSending {
            settleLastReply(markInterrupted: true)
        }
        if let label = dividerLabel, !label.isEmpty, messages.last?.role != .divider {
            messages.append(ChatMessage(role: .divider, text: label))
            transcriptRevision &+= 1
        }
    }

    /// Drop the bridge session without an RPC (the engine is being disconnected).
    func detach() {
        pollTask?.cancel()
        pollTask = nil
        resumePushWaiters()
        sending = false
        currentActivity = ""
        turnStartedAt = nil
        sessionID = nil
        lastClient = nil
        ownRun = nil
    }

    func newChat(_ app: AppModel? = nil) {
        if let app { saveCurrentSession(app) }
        resetSession()
        messages = []
        pendingAttachments = []
        archiveID = Self.makeArchiveID()
        pendingSeedHistory = nil
        error = nil
        modelSuggestion = nil
        pendingNotes = []
        usageIn = 0
        usageOut = 0
        ownRun = nil
        resetHistoryNavigation()
        transcriptRevision &+= 1
    }

    // MARK: - Composer file & image attachments

    private static let imageExtensions: [String: String] = [
        "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
        "webp": "image/webp", "gif": "image/gif",
    ]

    func addFileAttachment(url: URL) {
        guard url.isFileURL else { return }
        let path = url.path
        guard FileManager.default.fileExists(atPath: path),
              !pendingAttachments.contains(where: { $0.path == path }),
              pendingAttachments.count < 8 else { return }
        let ext = url.pathExtension.lowercased()
        if let mime = Self.imageExtensions[ext] {
            var dataURL: String? = nil
            if let raw = try? Data(contentsOf: url), raw.count <= 8 * 1024 * 1024 {
                dataURL = "data:\(mime);base64," + raw.base64EncodedString()
            }
            pendingAttachments.append(AssistantAttachment(
                kind: .image, name: url.lastPathComponent, path: path,
                mediaType: mime, dataURL: dataURL))
        } else {
            pendingAttachments.append(AssistantAttachment(
                kind: .file, name: url.lastPathComponent, path: path))
        }
    }

    func addPastedImage(_ image: NSImage, name: String = "pasted-image.png") {
        guard pendingAttachments.count < 8 else { return }
        let maxSide: CGFloat = 1600
        let orig = image.size
        guard orig.width > 0, orig.height > 0 else { return }
        let scale = min(1.0, maxSide / max(orig.width, orig.height))
        let target = NSSize(width: max(1, floor(orig.width * scale)),
                            height: max(1, floor(orig.height * scale)))
        let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: Int(target.width), pixelsHigh: Int(target.height),
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)
        guard let rep else { return }
        NSGraphicsContext.saveGraphicsState()
        if let ctx = NSGraphicsContext(bitmapImageRep: rep) {
            NSGraphicsContext.current = ctx
            ctx.imageInterpolation = .high
            image.draw(in: NSRect(origin: .zero, size: target),
                       from: NSRect(origin: .zero, size: orig),
                       operation: .copy, fraction: 1.0)
        }
        NSGraphicsContext.restoreGraphicsState()
        guard let png = rep.representation(using: .png, properties: [:]) else { return }
        pendingAttachments.append(AssistantAttachment(
            kind: .image, name: name, path: nil, mediaType: "image/png",
            dataURL: "data:image/png;base64," + png.base64EncodedString()))
    }

    func removeAttachment(id: UUID) {
        pendingAttachments.removeAll(where: { $0.id == id })
    }

    // MARK: - Persistent conversation history, export, regenerate & edit

    private func historySeedPayload(from list: [ChatMessage]) -> [[String: JSONValue]] {
        var turns: [[String: JSONValue]] = []
        for m in list where m.role == .user || m.role == .assistant {
            let trimmed = m.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            turns.append([
                "role": .string(m.role == .user ? "user" : "assistant"),
                "text": .string(trimmed),
            ])
        }
        return turns
    }

    private func archiveMessagesPayload() -> [JSONValue] {
        messages.compactMap { m -> JSONValue? in
            let roleStr: String
            switch m.role {
            case .user: roleStr = "user"
            case .assistant: roleStr = "assistant"
            case .divider: roleStr = "divider"
            }
            var obj: [String: JSONValue] = [
                "role": .string(roleStr), "text": .string(m.text),
            ]
            if !m.reasoning.isEmpty { obj["reasoning"] = .string(m.reasoning) }
            if !m.stepItems.isEmpty {
                obj["steps"] = .array(m.stepItems.map { s in
                    .object([
                        "name": .string(s.name), "call": .string(s.callLine),
                        "error": .bool(s.isError),
                    ])
                })
            }
            if !m.figures.isEmpty {
                obj["figures"] = .array(m.figures.map { f in
                    var fo: [String: JSONValue] = [
                        "kind": .string(f.kind), "title": .string(f.title),
                        "data_url": .string(f.dataURL),
                    ]
                    if let path = f.path { fo["path"] = .string(path) }
                    return .object(fo)
                })
            }
            return .object(obj)
        }
    }

    func saveCurrentSession(_ app: AppModel) {
        guard app.isConnected,
              messages.contains(where: { $0.role == .user || $0.role == .assistant }) else {
            return
        }
        var params: [String: JSONValue] = [
            "id": .string(archiveID),
            "provider": .string(provider?.id ?? ""),
            "model": .string(model),
            "dataset": .string((app.table?.source as NSString?)?.lastPathComponent ?? ""),
            "results": .string(resultsRead(app) ?? ""),
            "usage_in": .int(usageIn),
            "usage_out": .int(usageOut),
            "messages": .array(archiveMessagesPayload()),
        ]
        if let firstUser = messages.first(where: {
            $0.role == .user && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }) {
            let clean = firstUser.text.replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            params["title"] = .string(clean.count > 64 ? String(clean.prefix(61)) + "…" : clean)
        }
        Task { [weak self] in
            guard let self, let client = app.client else { return }
            if let reply = try? await client.call("assistant_history_save", params),
               let saved = try? reply.decoded(AssistantHistorySaveResponse.self) {
                if let idx = self.savedSessions.firstIndex(where: { $0.id == saved.session.id }) {
                    self.savedSessions[idx] = saved.session
                } else {
                    self.savedSessions.insert(saved.session, at: 0)
                }
            }
        }
    }

    func loadSavedSessions(_ app: AppModel) async {
        guard app.isConnected else { return }
        loadingHistory = true
        defer { loadingHistory = false }
        if let reply = try? await rpc(app, "assistant_history_list"),
           let res = try? reply.decoded(AssistantHistoryList.self) {
            savedSessions = res.sessions
        }
    }

    func restoreSavedSession(id: String, _ app: AppModel) async {
        guard app.isConnected, !sending else { return }
        saveCurrentSession(app)
        do {
            let reply = try await rpc(app, "assistant_history_load", ["id": .string(id)])
            let res = try reply.decoded(AssistantHistoryLoadResponse.self)
            let rec = res.session
            resetSession()
            archiveID = rec.id
            usageIn = rec.usageIn
            usageOut = rec.usageOut
            error = nil
            modelSuggestion = nil
            pendingNotes = []
            messages = rec.messages.map { dto in
                let role: ChatMessage.Role = dto.role == "user" ? .user
                    : (dto.role == "divider" ? .divider : .assistant)
                var m = ChatMessage(role: role, text: dto.text)
                if let r = dto.reasoning { m.reasoning = r }
                if let steps = dto.steps {
                    m.stepItems = steps.map {
                        AssistantStep(id: UUID().uuidString,
                                      name: $0.name.isEmpty ? $0.call : $0.name,
                                      args: "", output: "", isError: $0.error, completed: true)
                    }
                }
                if let figs = dto.figures { m.figures = figs }
                return m
            }
            let seeds = historySeedPayload(from: messages)
            pendingSeedHistory = seeds.isEmpty ? nil : seeds
            transcriptRevision &+= 1
        } catch {
            self.error = msg(error)
        }
    }

    func deleteSavedSession(id: String, _ app: AppModel) async {
        guard app.isConnected else { return }
        _ = try? await rpc(app, "assistant_history_delete", ["id": .string(id)])
        savedSessions.removeAll(where: { $0.id == id })
    }

    private func exportRecord(_ app: AppModel) -> [String: JSONValue] {
        [
            "id": .string(archiveID),
            "provider": .string(provider?.id ?? ""),
            "model": .string(model),
            "dataset": .string((app.table?.source as NSString?)?.lastPathComponent ?? ""),
            "results": .string(resultsRead(app) ?? ""),
            "usage_in": .int(usageIn),
            "usage_out": .int(usageOut),
            "messages": .array(archiveMessagesPayload()),
        ]
    }

    func exportMarkdown(_ app: AppModel) {
        guard !messages.isEmpty else { return }
        let record = exportRecord(app)
        Task {
            do {
                let reply = try await rpc(app, "assistant_history_export",
                                          ["record": .object(record)])
                let res = try reply.decoded(AssistantHistoryExportResponse.self)
                let panel = NSSavePanel()
                panel.nameFieldStringValue = "normet_chat_\(archiveID).md"
                panel.allowedContentTypes = [.plainText]
                panel.canCreateDirectories = true
                if panel.runModal() == .OK, let url = panel.url {
                    try res.markdown.write(to: url, atomically: true, encoding: .utf8)
                    appendSystemNote(app.language.text(
                        "Exported conversation to \(url.lastPathComponent).",
                        "已将对话导出为 \(url.lastPathComponent)。"))
                }
            } catch {
                self.error = msg(error)
            }
        }
    }

    func exportBundle(_ app: AppModel) {
        guard !messages.isEmpty else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "normet_chat_\(archiveID).zip"
        panel.allowedContentTypes = [.zip]
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let record = exportRecord(app)
        Task {
            do {
                let reply = try await rpc(app, "assistant_history_export_bundle", [
                    "path": .string(url.path), "record": .object(record),
                ])
                let res = try reply.decoded(AssistantHistoryBundleResponse.self)
                appendSystemNote(res.figures > 0
                    ? app.language.text(
                        "Exported bundle \(url.lastPathComponent) (\(res.figures) figure(s)).",
                        "已打包导出 \(url.lastPathComponent)（含 \(res.figures) 张图像）。")
                    : app.language.text("Exported bundle \(url.lastPathComponent).",
                                        "已打包导出 \(url.lastPathComponent)。"))
            } catch {
                self.error = msg(error)
            }
        }
    }

    /// Remove the trailing assistant reply and resend the last user prompt on a cleanly
    /// re-seeded session so the model never sees the discarded draft.
    func regenerateLastReply(_ app: AppModel) {
        guard !sending,
              let uIdx = messages.lastIndex(where: { $0.role == .user }) else { return }
        let prompt = messages[uIdx].text
        let prior = Array(messages[..<uIdx])
        messages = prior
        let seeds = historySeedPayload(from: prior)
        pendingSeedHistory = seeds.isEmpty ? nil : seeds
        resetSession()
        send(app, prompt, typed: false)
    }

    /// Rewind the conversation to a prior user message, putting its text back in `draft`.
    func editAndResend(messageID: UUID) {
        guard !sending,
              let idx = messages.firstIndex(where: { $0.id == messageID && $0.role == .user })
        else { return }
        draft = messages[idx].text
        let prior = Array(messages[..<idx])
        messages = prior
        let seeds = historySeedPayload(from: prior)
        pendingSeedHistory = seeds.isEmpty ? nil : seeds
        resetSession()
        transcriptRevision &+= 1
    }

    func stop(_ app: AppModel) {
        guard sending else { return }
        currentActivity = app.language.text("Stopping…", "正在停止…")
        guard let id = sessionID else {
            // Stop arrived while `assistant_start` is still in flight.
            cancelBeforeStart = true
            pollTask?.cancel()
            pollTask = nil
            sending = false
            currentActivity = ""
            turnStartedAt = nil
            settleLastReply(markInterrupted: true)
            return
        }
        Task { [weak self] in
            do {
                _ = try await self?.rpc(app, "assistant_cancel", ["session_id": .string(id)])
            } catch {
                self?.currentActivity = ""
            }
        }
    }

    func setMode(_ app: AppModel) {
        guard let id = sessionID else { return }
        Task {
            _ = try? await rpc(app, "assistant_set_mode", [
                "session_id": .string(id), "auto": .bool(auto), "arbiter": .bool(arbiter),
            ])
        }
    }

    /// Push fresh window context to an idle session so the backend never lags behind edits.
    func syncContext(_ app: AppModel) {
        guard let id = sessionID, !sending else { return }
        Task {
            _ = try? await rpc(app, "assistant_context", [
                "session_id": .string(id), "context": context(app),
            ])
        }
    }

    func contextLabel(_ app: AppModel) -> String {
        var parts: [String] = []
        if let table = app.table {
            parts.append(app.language.text("Table: ", "表格：") + (table.source as NSString).lastPathComponent)
        } else {
            parts.append(app.language.text("Table: none", "表格：无"))
        }
        parts.append(app.language.text("target: ", "目标：")
                     + (app.target.isEmpty ? app.language.text("none", "无") : app.target))
        if let run = app.runArchive {
            parts.append(app.language.text("run: ", "运行：") + (run as NSString).lastPathComponent)
        }
        return parts.joined(separator: " · ")
    }

    func resultsRead(_ app: AppModel) -> String? {
        if let own = ownRun, app.resultsChanges == seenChanges {
            return own.path
        }
        return app.normalisedPath
    }

    func lookAtResults(_ app: AppModel) {
        guard app.resultsChanges != seenChanges else { return }
        seenChanges = app.resultsChanges
        ownRun = nil
    }

    func take(_ fit: AssistantFit, _ app: AppModel) {
        ownRun = fit
        if auto, fit.isRunArchive, !fit.path.isEmpty {
            app.chooseRun(fit.path)
            seenChanges = app.resultsChanges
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
            pendingNotes.append(app.language.text(
                "[The set-up was \(actor): target \(target); predictors "
                    + proposal.predictors.joined(separator: ", ") + "; training started.]",
                "[已\(proposal.carriedOut ? "自动" : "")应用建模设置：目标 \(target)；预测变量 "
                    + proposal.predictors.joined(separator: "、") + "；训练已开始。]"))
        } else {
            pendingNotes.append(app.language.text(
                "[The set-up was \(actor): target \(target); predictors "
                    + proposal.predictors.joined(separator: ", ")
                    + "; the chain's train step fits it.]",
                "[已\(proposal.carriedOut ? "自动" : "")应用建模设置：目标 \(target)；预测变量 "
                    + proposal.predictors.joined(separator: "、") + "；由流程的训练步骤拟合。]"))
        }
    }

    /// Apply factor names where a backend's naming tool emitted them. Normet has no
    /// naming tool, so this runs only when one is ported; the RPC would say so.
    func applyNames(messageID: UUID, index: Int, _ app: AppModel) {
        guard let mIdx = messages.firstIndex(where: { $0.id == messageID }),
              messages[mIdx].namesProposals.indices.contains(index) else { return }
        let prop = messages[mIdx].namesProposals[index]
        messages[mIdx].namesProposals[index].applyError = nil
        Task {
            do {
                var params: [String: JSONValue] = [
                    "results": .string(prop.results),
                    "names": .array(prop.names.map { .string($0) }),
                ]
                if let sid = sessionID { params["session_id"] = .string(sid) }
                let answer = try await rpc(app, "assistant_apply_names", params)
                let target = answer["results"]?.stringValue ?? prop.results
                if let idx = messages.firstIndex(where: { $0.id == messageID }),
                   messages[idx].namesProposals.indices.contains(index) {
                    messages[idx].namesProposals[index].applied = true
                    messages[idx].namesProposals[index].appliedPath = target
                }
                ownRun = AssistantFit(path: target, kind: "run", summary: target,
                                       derivedFrom: prop.results)
                pendingNotes.append(
                    "[The analyst applied the proposed factor names: \(prop.names.joined(separator: ", ")).]")
            } catch {
                if let idx = messages.firstIndex(where: { $0.id == messageID }),
                   messages[idx].namesProposals.indices.contains(index) {
                    messages[idx].namesProposals[index].applyError = msg(error)
                }
            }
        }
    }

    /// Write a report interpretation where a backend's interpretation tool emitted one.
    func applyInterpretation(messageID: UUID, index: Int, _ app: AppModel) {
        guard let mIdx = messages.firstIndex(where: { $0.id == messageID }),
              messages[mIdx].interpretations.indices.contains(index) else { return }
        let prop = messages[mIdx].interpretations[index]
        messages[mIdx].interpretations[index].applyError = nil
        Task {
            do {
                var params: [String: JSONValue] = [
                    "results": .string(prop.results), "text": .string(prop.text),
                    "lang": .string(prop.lang), "model": .string(model),
                    "provider": .string(provider?.id ?? ""),
                ]
                if let sid = sessionID { params["session_id"] = .string(sid) }
                _ = try await rpc(app, "assistant_apply_interpretation", params)
                if let idx = messages.firstIndex(where: { $0.id == messageID }),
                   messages[idx].interpretations.indices.contains(index) {
                    messages[idx].interpretations[index].applied = true
                }
                pendingNotes.append("[The analyst wrote the Interpretation section into the report.]")
            } catch {
                if let idx = messages.firstIndex(where: { $0.id == messageID }),
                   messages[idx].interpretations.indices.contains(index) {
                    messages[idx].interpretations[index].applyError = msg(error)
                }
            }
        }
    }

    /// Stage a reference-profile constraint into the model form. Normet's model has no
    /// reference profiles, so the card records the proposal and leaves the form as is.
    func applyConstraints(messageID: UUID, index: Int, _ app: AppModel) {
        guard let mIdx = messages.firstIndex(where: { $0.id == messageID }),
              messages[mIdx].constraintProposals.indices.contains(index) else { return }
        let prop = messages[mIdx].constraintProposals[index]
        messages[mIdx].constraintProposals[index].applied = true
        app.panel = .model
        pendingNotes.append(
            "[The analyst staged reference constraints \(prop.spec) (a-value \(String(format: "%g", prop.aValue))).]")
    }

    func applyOpening(messageID: UUID, index: Int, path: String, _ app: AppModel) {
        guard FileManager.default.fileExists(atPath: path) else {
            if let mIdx = messages.firstIndex(where: { $0.id == messageID }),
               messages[mIdx].openings.indices.contains(index) {
                messages[mIdx].openings[index].openError = app.language.text(
                    "File not found: \(path)", "未找到文件：\(path)")
            }
            return
        }
        if let mIdx = messages.firstIndex(where: { $0.id == messageID }),
           messages[mIdx].openings.indices.contains(index) {
            messages[mIdx].openings[index].applied = true
            messages[mIdx].openings[index].openError = nil
        }
        let short = (path as NSString).lastPathComponent
        pendingNotes.append("[The analyst opened \(short) on screen.]")
        openFile(path, app)
    }

    /// The extensions the window itself opens; anything else is revealed in Finder.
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
            messages[mIdx].saves[index].isSaving = false
            messages[mIdx].saves[index].saveError = nil
            messages[mIdx].saves[index].savedNote = note
            messages[mIdx].saves[index].savedFolder = folder
        }
        let actorEN = automatic ? "Automatically" : "The analyst"
        let actorZH = automatic ? "已自动" : "分析者"
        pendingNotes.append(app.language.text(
            "[\(actorEN) saved \(writtenCount) file(s) into \(folder).]",
            "[\(actorZH)保存了 \(writtenCount) 个文件到 \(folder)。]"))
        transcriptRevision &+= 1
    }

    func retryAutoSave(messageID: UUID, index: Int, _ app: AppModel) {
        guard let mIdx = messages.firstIndex(where: { $0.id == messageID }),
              messages[mIdx].saves.indices.contains(index) else { return }
        let save = messages[mIdx].saves[index]
        guard !save.autoFolder.isEmpty else { return }
        Task {
            await performAutoSave(messageID: messageID, index: index,
                                  save: save, folder: save.autoFolder, app: app)
        }
    }

    /// Make a run archive the one the run-archive steps read, or a result file the
    /// one the series panels show.
    func makeFitActive(_ fit: AssistantFit, _ app: AppModel) {
        ownRun = fit
        seenChanges = app.resultsChanges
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

    func updateSaveFolder(_ folder: String, _ app: AppModel) {
        let clean = folder.trimmingCharacters(in: .whitespacesAndNewlines)
        saveFolder = clean
        saveSettings(app, ["save_folder": .string(clean)])
    }

    func appendSystemNote(_ text: String) {
        if let last = messages.indices.last, messages[last].role == .assistant {
            messages[last].notes.append(text)
        } else {
            messages.append(ChatMessage(role: .divider, text: text))
        }
        transcriptRevision &+= 1
    }

    // MARK: - Session & push-driven streaming turn

    private func rpc(_ app: AppModel, _ method: String,
                     _ params: [String: JSONValue] = [:],
                     timeout: TimeInterval = 300) async throws -> JSONValue {
        guard let client = app.client else { throw BridgeError.notStarted }
        return try await client.call(method, params, timeout: timeout)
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
        if let panel = app.panel { ctx["panel"] = .string(panel.rawValue) }

        var bits: [String] = []
        if let table = app.table {
            bits.append("\(table.rows) rows, \(table.columns.count) columns")
            if let start = table.start, let end = table.end { bits.append("\(start) → \(end)") }
        }
        if !bits.isEmpty { ctx["dataset_summary"] = .string(bits.joined(separator: ", ")) }
        if let result = resultsRead(app) {
            ctx["results_summary"] = .string(
                app.language.text("normalised results ", "归一化结果 ")
                    + (result as NSString).lastPathComponent)
        }
        // A list of the running job records, as normet_assistant.state_parts reads
        // them; a bare count loses the job's name in the model's state line.
        var activeJobs: [JSONValue] = []
        if let job = app.job, !job.isFinished {
            activeJobs.append(.object([
                "id": .string(job.id),
                "kind": .string(job.label.isEmpty ? job.state : job.label),
            ]))
        }
        if !activeJobs.isEmpty { ctx["active_jobs"] = .array(activeJobs) }
        if let scan = app.currentResultPath, app.decompositionPath == scan {
            ctx["scan_summary"] = .string((scan as NSString).lastPathComponent)
        }
        return .object(ctx)
    }

    private func ensureSession(_ app: AppModel) async throws -> String {
        lastApp = app
        if let id = sessionID, lastClient === app.client { return id }
        sessionID = nil
        guard let p = provider else {
            throw BridgeError.failed(app.language.text(
                "No provider selected.", "未选择智能体或模型提供方。"))
        }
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
        if let seeds = pendingSeedHistory, !seeds.isEmpty {
            params["history"] = .array(seeds.map { .object($0) })
        }
        let reply = try await rpc(app, "assistant_start", params)
        let started = try reply.decoded(SessionStart.self)
        pendingSeedHistory = nil
        if Task.isCancelled || cancelBeforeStart {
            cancelBeforeStart = false
            Task { [weak self] in
                _ = try? await self?.rpc(app, "assistant_close",
                                          ["session_id": .string(started.sessionID)])
            }
            throw CancellationError()
        }
        lastClient = app.client
        sessionID = started.sessionID
        // Re-sync modes in case Auto/Arbiter changed while `assistant_start` ran.
        setMode(app)
        return started.sessionID
    }

    func send(_ app: AppModel, _ text: String, typed: Bool = true) {
        let rawPrompt = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachments = typed ? pendingAttachments : []
        let prompt = rawPrompt.isEmpty && !attachments.isEmpty
            ? app.language.text("Please inspect the attached item(s).", "请查看并分析所附内容。")
            : rawPrompt
        guard !prompt.isEmpty, !sending else { return }
        error = nil
        modelSuggestion = nil
        cancelBeforeStart = false
        if typed {
            pendingAttachments = []
            if !rawPrompt.isEmpty { recordTyped(rawPrompt, app) }
        }
        lookAtResults(app)
        var userMsg = ChatMessage(role: .user, text: prompt)
        userMsg.attachments = attachments
        messages.append(userMsg)
        messages.append(ChatMessage(role: .assistant))
        transcriptRevision &+= 1
        let notesToSend = pendingNotes
        pendingNotes = []
        sending = true
        turnStartedAt = Date()
        currentActivity = app.language.text("Thinking…", "思考中…")
        pollTask = Task { await self.run(app, prompt, notes: notesToSend, attachments: attachments) }
    }

    private func run(_ app: AppModel, _ prompt: String, notes: [String],
                     attachments: [AssistantAttachment] = []) async {
        var sentOK = false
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
            if !attachments.isEmpty {
                sendParams["attachments"] = .array(attachments.map { att in
                    var obj: [String: JSONValue] = [
                        "kind": .string(att.kind.rawValue), "name": .string(att.name),
                    ]
                    if let p = att.path { obj["path"] = .string(p) }
                    if let mt = att.mediaType { obj["media_type"] = .string(mt) }
                    if let du = att.dataURL { obj["data_url"] = .string(du) }
                    return .object(obj)
                })
            }
            _ = try await rpc(app, "assistant_send", sendParams)
            sentOK = true
            while !Task.isCancelled {
                let reply = try await rpc(app, "assistant_poll", ["session_id": .string(id)])
                let poll = try reply.decoded(AssistantPoll.self)
                if !poll.events.isEmpty { apply(poll.events, app) }
                if !poll.active { break }
                // Sleep until the bridge pushes `{"event": "assistant"}`, or 1.2 s.
                await waitForPushOrFallback(nanoseconds: 1_200_000_000)
            }
        } catch {
            if !Task.isCancelled {
                self.error = msg(error)
                // Remove the empty placeholder when submission failed before any output.
                if !sentOK, let last = messages.indices.last,
                   messages[last].role == .assistant,
                   messages[last].text.isEmpty,
                   messages[last].stepItems.isEmpty {
                    messages.remove(at: last)
                }
            }
        }
        if !Task.isCancelled {
            settleLastReply(markInterrupted: false)
            sending = false
            currentActivity = ""
            turnStartedAt = nil
            transcriptRevision &+= 1
            saveCurrentSession(app)
        }
    }

    private func settleLastReply(markInterrupted: Bool) {
        guard let last = messages.indices.last, messages[last].role == .assistant else { return }
        let (clean, next) = AssistantNextSuggestion.split(messages[last].rawText)
        messages[last].text = clean
        if let next, !markInterrupted { modelSuggestion = next }
        if markInterrupted { messages[last].interrupted = true }
        let settledNow = Date()
        for i in messages[last].stepItems.indices where !messages[last].stepItems[i].completed {
            messages[last].stepItems[i].completed = true
            if messages[last].stepItems[i].finishedAt == nil {
                messages[last].stepItems[i].finishedAt = settledNow
            }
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
            case "reasoning":
                if let r = e.text?.trimmingCharacters(in: .whitespacesAndNewlines), !r.isEmpty {
                    if !messages[last].reasoning.isEmpty { messages[last].reasoning += "\n\n" }
                    messages[last].reasoning += r
                    currentActivity = app.language.text("Reasoning…", "深度推理中…")
                }
            case "reasoning_delta":
                if let r = e.text, !r.isEmpty {
                    messages[last].reasoning += r
                    currentActivity = app.language.text("Reasoning…", "深度推理中…")
                }
            case "figure":
                let fig = AssistantFigure(
                    kind: e.kind ?? "figure",
                    title: e.title ?? e.kind ?? app.language.text("Figure", "图像"),
                    dataURL: e.dataURL ?? "", path: e.path)
                if !fig.dataURL.isEmpty || (fig.path?.isEmpty == false) {
                    messages[last].figures.append(fig)
                }
            case "step":
                if let n = e.name {
                    let stepID = e.id ?? UUID().uuidString
                    messages[last].stepItems.append(AssistantStep(
                        id: stepID, name: n, args: e.args ?? "", startedAt: Date()))
                    currentActivity = "\(n)…"
                }
            case "tool_result":
                let idx = messages[last].stepItems.firstIndex { step in
                    if let eid = e.id, !eid.isEmpty { return step.id == eid }
                    return !step.completed && step.name == (e.name ?? "")
                }
                if let idx {
                    messages[last].stepItems[idx].output = e.text ?? ""
                    messages[last].stepItems[idx].progress = ""
                    messages[last].stepItems[idx].isError = (e.error == true)
                    messages[last].stepItems[idx].completed = true
                    messages[last].stepItems[idx].finishedAt = Date()
                }
                currentActivity = app.language.text("Thinking…", "思考中…")
            case "progress":
                if let line = e.text?.trimmingCharacters(in: .whitespacesAndNewlines), !line.isEmpty {
                    currentActivity = line
                    if let runningIdx = messages[last].stepItems.lastIndex(where: { !$0.completed }) {
                        messages[last].stepItems[runningIdx].progress = line
                    }
                }
            case "note":
                if let t = e.text?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty {
                    messages[last].notes.append(t)
                    currentActivity = t
                }
            case "usage":
                usageIn += e.input ?? 0
                usageOut += e.output ?? 0
            case "suggestion":
                if let t = e.text, !t.isEmpty { modelSuggestion = t }
            case "claim_audit":
                if let st = e.status, let chk = e.checked, chk > 0 {
                    messages[last].claimAudit = AssistantClaimAudit(
                        status: st,
                        checked: chk,
                        matched: e.matched ?? chk,
                        flagged: e.flagged ?? [],
                        summary: e.summary ?? ""
                    )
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
                    factors: factors, target: target, predictors: predictors,
                    confidence: e.confidence ?? "", reasons: e.reasons ?? "",
                    changeIf: e.changeIf ?? "", bend: e.bend,
                    bendSummary: e.bendSummary, carriedOut: e.carriedOut == true)
                let proposalIndex = messages[last].proposals.count
                messages[last].proposals.append(proposal)
                // Full automatic ticks the set-up at once; the chain's train step fits.
                if proposal.carriedOut {
                    applyProposal(messageID: msgID, index: proposalIndex, app, train: false)
                }
            case "names":
                if let names = e.names, !names.isEmpty {
                    messages[last].namesProposals.append(AssistantNamesProposal(
                        names: names, reasons: e.reasons ?? "",
                        results: e.results ?? resultsRead(app) ?? "",
                        adjudication: e.adjudication ?? [],
                        carriedOut: e.carriedOut == true))
                }
            case "interpretation":
                if let body = e.text, !body.isEmpty {
                    messages[last].interpretations.append(AssistantInterpretationProposal(
                        text: body, reasons: e.reasons ?? "",
                        lang: e.lang ?? app.language.rawValue,
                        results: e.results ?? resultsRead(app) ?? "",
                        carriedOut: e.carriedOut == true))
                }
            case "constraints":
                if let profiles = e.profiles, !profiles.isEmpty {
                    messages[last].constraintProposals.append(AssistantConstraintsProposal(
                        profiles: profiles, aValue: e.aValue ?? 0.2, spec: e.spec ?? "",
                        summary: e.summary ?? "", reasons: e.reasons ?? "",
                        results: e.results ?? resultsRead(app) ?? ""))
                }
            case "open":
                if let path = e.path, !path.isEmpty {
                    let opening = AssistantOpening(path: path, reasons: e.reasons ?? "",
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
                        carriedOut: carried, autoFolder: autoFolder,
                        isSaving: carried && !autoFolder.isEmpty)
                    let saveIdx = messages[last].saves.count
                    messages[last].saves.append(saveItem)
                    if carried, !autoFolder.isEmpty {
                        Task {
                            await performAutoSave(messageID: msgID, index: saveIdx,
                                                  save: saveItem, folder: autoFolder, app: app)
                        }
                    }
                }
            case "error":
                messages[last].failed = true
                let errLine = e.text ?? app.language.text("Error", "错误")
                messages[last].rawText += (messages[last].rawText.isEmpty ? "" : "\n") + errLine
                messages[last].text = AssistantNextSuggestion.withoutPartial(messages[last].rawText)
            case "done":
                settleLastReply(markInterrupted: false)
            default: break
            }
        }
        transcriptRevision &+= 1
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
                              writtenCount: written.count, note: note, automatic: true, app: app)
        } catch {
            if let mIdx = messages.firstIndex(where: { $0.id == messageID }),
               messages[mIdx].saves.indices.contains(index) {
                messages[mIdx].saves[index].isSaving = false
                messages[mIdx].saves[index].saveError = msg(error)
                transcriptRevision &+= 1
            }
        }
    }

    /// Carry out a save card with the bridge's own writers.
    func saveItems(_ save: AssistantSave, folder: String, app: AppModel) async throws -> [String] {
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        let reply = try await rpc(app, "assistant_save_items", [
            "folder": .string(folder),
            "items": .array(save.items.map { .string($0) }),
            "data_path": .string(app.tablePath ?? ""),
            "results_path": .string(save.results),
            "lang": .string(app.language.rawValue),
        ], timeout: 900)
        return (reply["written"]?.arrayValue ?? []).compactMap(\.stringValue)
    }
}

extension AssistantProvider {
    /// A server on this machine, whose readings never leave it.
    var isLocal: Bool { kind == "local" }
}

extension AppModel {
    /// A cheap fingerprint of the result-bearing paths, so a run the analyst opened
    /// by hand is noticed even where no explicit change counter is kept.
    var resultsChanges: Int {
        var hasher = Hasher()
        hasher.combine(tablePath)
        hasher.combine(normalisedPath)
        hasher.combine(runArchive)
        hasher.combine(decompositionPath)
        return hasher.finalize() & 0x7fff_ffff
    }
}

import Foundation

/// A JSON value, decoded without knowing its shape.
///
/// The bridge answers with differently shaped payloads per method; decoding into
/// this enum and reading what a panel needs keeps the wire free of one giant
/// optional struct. Encoding it back is what a request uses.
enum JSONValue: Codable, Hashable, Sendable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Double.self) {
            self = .double(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: JSONValue].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "not a JSON value")
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case let .bool(value): try container.encode(value)
        case let .int(value): try container.encode(value)
        case let .double(value): try container.encode(value)
        case let .string(value): try container.encode(value)
        case let .array(value): try container.encode(value)
        case let .object(value): try container.encode(value)
        }
    }

    subscript(key: String) -> JSONValue? {
        if case let .object(fields) = self { return fields[key] }
        return nil
    }

    var stringValue: String? {
        switch self {
        case let .string(value): value
        case let .int(value): String(value)
        case let .double(value): String(value)
        default: nil
        }
    }

    var boolValue: Bool? {
        if case let .bool(value) = self { return value }
        return nil
    }

    var intValue: Int? {
        switch self {
        case let .int(value): value
        case let .double(value): Int(value)
        default: nil
        }
    }

    var doubleValue: Double? {
        switch self {
        case let .double(value): value
        case let .int(value): Double(value)
        default: nil
        }
    }

    var arrayValue: [JSONValue]? {
        if case let .array(value) = self { return value }
        return nil
    }

    var objectValue: [String: JSONValue]? {
        if case let .object(value) = self { return value }
        return nil
    }

    /// A control argument: `nil` becomes JSON null, which the bridge reads as "leave
    /// it at the engine's default".
    static func optional(_ value: String?) -> JSONValue {
        value.map { .string($0) } ?? .null
    }

    static func optional(_ value: Int?) -> JSONValue {
        value.map { .int($0) } ?? .null
    }

    static func optional(_ value: Double?) -> JSONValue {
        value.map { .double($0) } ?? .null
    }
}

// MARK: - The payloads the panels read

struct EngineInfo: Sendable, Equatable {
    var version: String
    var python: String
    var repo: String
    var jobs: String
    var commands: [String]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
              let version = object["version"]?.stringValue,
              let repo = object["repo"]?.stringValue
        else { return nil }
        self.version = version
        self.python = object["python"]?.stringValue ?? ""
        self.repo = repo
        self.jobs = object["jobs"]?.stringValue ?? ""
        self.commands = object["commands"]?.arrayValue?.compactMap(\.stringValue) ?? []
    }
}

struct ExampleTable: Sendable, Identifiable, Equatable {
    var id: String { key }
    var key: String
    var title: String
    var about: String

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let key = object["key"]?.stringValue else {
            return nil
        }
        self.key = key
        self.title = object["title"]?.stringValue ?? key
        self.about = object["about"]?.stringValue ?? ""
    }
}

struct FieldSummary: Sendable, Identifiable, Equatable {
    var id: String { name }
    var name: String
    var numeric: Bool
    var role: String
    var missing: Int
    var minimum: Double?
    var maximum: Double?

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let name = object["name"]?.stringValue else {
            return nil
        }
        self.name = name
        self.numeric = object["numeric"]?.boolValue ?? false
        self.role = object["role"]?.stringValue ?? "other"
        self.missing = object["missing"]?.intValue ?? 0
        self.minimum = object["min"]?.doubleValue
        self.maximum = object["max"]?.doubleValue
    }
}

/// One variable's mean over a cycle, with the mean's 95 % confidence band.
struct CycleSeries: Sendable, Equatable, Identifiable {
    var name: String
    var mean: [Double?]
    var low: [Double?]
    var high: [Double?]

    var id: String { name }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let name = object["name"]?.stringValue else {
            return nil
        }
        self.name = name
        self.mean = object["mean"]?.arrayValue?.map(\.doubleValue) ?? []
        self.low = object["low"]?.arrayValue?.map(\.doubleValue) ?? []
        self.high = object["high"]?.arrayValue?.map(\.doubleValue) ?? []
    }
}

/// A record's diurnal, weekly or seasonal profile — the Qt Data tab's Cycles.
struct CycleProfile: Sendable, Equatable, Identifiable {
    var cycle: String
    var label: String
    var x: [String]
    var series: [CycleSeries]

    var id: String { cycle }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let cycle = object["cycle"]?.stringValue else {
            return nil
        }
        self.cycle = cycle
        self.label = object["label"]?.stringValue ?? cycle
        self.x = object["x"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.series = (object["series"]?.arrayValue ?? []).compactMap(CycleSeries.init)
    }
}

/// A column's count, missing share and spread — the Qt Data tab's Statistics.
struct ColumnStats: Sendable, Equatable, Identifiable {
    var name: String
    var values: Int
    var missingPct: Double
    var numeric: Bool
    var mean: Double?
    var sd: Double?
    var minimum: Double?
    var q25: Double?
    var median: Double?
    var q75: Double?
    var maximum: Double?

    var id: String { name }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let name = object["name"]?.stringValue else {
            return nil
        }
        self.name = name
        self.values = object["values"]?.intValue ?? 0
        self.missingPct = object["missing_pct"]?.doubleValue ?? 0
        self.numeric = object["numeric"]?.boolValue ?? false
        self.mean = object["mean"]?.doubleValue
        self.sd = object["sd"]?.doubleValue
        self.minimum = object["min"]?.doubleValue
        self.q25 = object["q25"]?.doubleValue
        self.median = object["median"]?.doubleValue
        self.q75 = object["q75"]?.doubleValue
        self.maximum = object["max"]?.doubleValue
    }
}

struct TableSummary: Sendable, Equatable {
    var source: String
    var rows: Int
    var columns: [String]
    var start: String?
    var end: String?
    /// The record's time step in words, English then Chinese.
    var step: [String]
    var fields: [FieldSummary]
    /// The first rows, as the engine read them.
    var preview: [[String: JSONValue]]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let rows = object["rows"]?.intValue else {
            return nil
        }
        self.source = object["source"]?.stringValue ?? ""
        self.rows = rows
        self.columns = object["columns"]?.arrayValue?.compactMap(\.stringValue) ?? []
        let span = object["span"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.start = span.count == 2 ? span[0] : nil
        self.end = span.count == 2 ? span[1] : nil
        self.step = object["step"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.fields = object["fields"]?.arrayValue?.compactMap(FieldSummary.init) ?? []
        self.preview = object["preview"]?.arrayValue?.compactMap(\.objectValue) ?? []
    }

    var numericFields: [FieldSummary] { fields.filter(\.numeric) }
    var targetFields: [FieldSummary] { numericFields.filter { $0.role == "target" } }
    var metFields: [FieldSummary] { numericFields.filter { $0.role == "met" } }
}

struct JobStatus: Sendable, Identifiable, Equatable {
    var id: String
    var state: String
    var label: String
    var command: String
    /// Seconds the job ran, or has run so far; nil where the engine cannot say.
    var elapsed: Double?
    var folder: String
    var files: [String]
    var tail: String

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let id = object["id"]?.stringValue else { return nil }
        self.id = id
        self.state = object["state"]?.stringValue ?? "unknown"
        self.label = object["label"]?.stringValue ?? ""
        self.command = object["command"]?.stringValue ?? ""
        self.elapsed = object["elapsed"]?.doubleValue
        self.folder = object["folder"]?.stringValue ?? ""
        self.files = object["files"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.tail = object["tail"]?.stringValue ?? ""
    }

    var isFinished: Bool { state == "done" || state == "failed" }
    var outputPath: String? {
        files.first { $0.hasSuffix(".csv") }
    }
}

/// What a fit is given: the table, the target, the predictors and the backend.
struct FitSettings: Sendable, Equatable {
    var table: String
    var target: String
    var covariates: [String]
    var timeVariables: [String]
    var backend: String
    var split = SplitSettings()
    /// The chosen backend's settings, as the engine's `model_config`.
    var modelConfig: [String: JSONValue] = [:]

    /// The backend that fits in milliseconds and averages over the weather without
    /// random draws. It has no hyperparameters and builds its own calendar terms.
    static let worldModel = "world_model"

    var isWorldModel: Bool { backend == Self.worldModel }

    var predictors: [String] { covariates + timeVariables }

    /// The backend and how hard it searches, in a few words.
    func summary(_ language: Language) -> String {
        if isWorldModel { return language.text("World model (fast track)", "世界模型（快轨）") }
        let name = backend == "flaml" ? "FLAML" : "LightGBM"
        let key = backend == "flaml" ? "max_iter" : "n_trials"
        guard let trials = modelConfig[key]?.intValue else { return name }
        return language.text("\(name) · \(trials) trials", "\(name) · 搜索 \(trials) 次")
    }

    /// The command-line options that hand these settings to a fitting command.
    var options: [String] {
        var options = [
            "--backend", backend, "--split-method", split.method,
            "--train-fraction", String(split.trainFraction), "--seed", String(split.seed),
        ]
        options += modelConfigOptions
        return options
    }

    /// The flags walk-forward validation takes: the backend's settings and the
    /// seed, not the split's (every fold splits on time).
    var cvOptions: [String] {
        ["--backend", backend] + modelConfigOptions + ["--seed", String(split.seed)]
    }

    /// The `--model-config` flag and its JSON, for the commands that take one.
    var modelConfigOptions: [String] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard !modelConfig.isEmpty,
            let data = try? encoder.encode(JSONValue.object(modelConfig))
        else { return [] }
        return ["--model-config", String(decoding: data, as: UTF8.self)]
    }
}

/// The model a `train` job saved, and what it was fitted on.
struct TrainedModel: Sendable, Equatable {
    var runPath: String
    var settings: FitSettings
    /// The working table's revision when it was fitted: other rows mean another model.
    var tableRevision: Int = 0
}

/// A model's statistics on one split, as `normet train --out` writes them.
struct FitStatistic: Sendable, Equatable, Identifiable {
    var id: String { split }
    var split: String
    var rows: Int?
    var r2: Double?
    var rmse: Double?
    var bias: Double?

    init?(_ record: [String: JSONValue]) {
        guard let split = record["set"]?.stringValue else { return nil }
        self.split = split
        self.rows = record["n"]?.intValue
        self.r2 = record["R2"]?.doubleValue
        self.rmse = record["RMSE"]?.doubleValue
        self.bias = record["MB"]?.doubleValue
    }
}

/// One span of time the analyst leaves out of the working table.
struct ExclusionSpan: Identifiable, Sendable, Equatable {
    var start: String
    var end: String
    var id: String { "\(start)/\(end)" }

    init?(start: String, end: String) {
        self.start = start
        self.end = end
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
            let start = object["start"]?.stringValue,
            let end = object["end"]?.stringValue
        else { return nil }
        self.init(start: start, end: end)
    }

    /// The span as the list shows it: the day or the minute it starts and ends on.
    var text: String {
        guard let from = Self.minute(start), let to = Self.minute(end) else {
            return "\(start) .. \(end)"
        }
        return from == to ? from : "\(from) .. \(to)"
    }

    private static func minute(_ iso: String) -> String? {
        let trimmed = String(iso.prefix(16)).replacingOccurrences(of: "T", with: " ")
        return trimmed.isEmpty ? nil : trimmed
    }
}

/// Physics and memory features derived from the working table's meteorology.
struct FeatureAddition: Sendable, Equatable {
    var path: String
    var added: [String]
    var rows: Int

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let path = object["path"]?.stringValue else {
            return nil
        }
        self.path = path
        self.added = object["added"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.rows = object["rows"]?.intValue ?? 0
    }
}

/// One regime of a segmented trend.
struct TrendSegment: Identifiable, Sendable, Equatable {
    var start: String
    var end: String
    var n: Int
    var slopePerYear: Double?
    var slope: Double
    var ciLow: Double
    var ciHigh: Double

    var id: String { "\(start)/\(end)" }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
            let start = object["start"]?.stringValue,
            let end = object["end"]?.stringValue
        else { return nil }
        self.start = start
        self.end = end
        self.n = object["n"]?.intValue ?? 0
        self.slopePerYear = object["slope_per_year"]?.doubleValue
        self.slope = object["slope"]?.doubleValue ?? .nan
        self.ciLow = object["ci_low"]?.doubleValue ?? .nan
        self.ciHigh = object["ci_high"]?.doubleValue ?? .nan
    }

    /// The segment's span as a list shows it: the day it starts and ends on.
    var text: String {
        let from = String(start.prefix(10))
        let to = String(end.prefix(10))
        return from == to ? from : "\(from) … \(to)"
    }
}

/// One residual-scale band of the multi-scale decomposition.
struct MultiscaleBand: Identifiable, Sendable, Equatable {
    var key: String
    var sigma: Double

    var id: String { key }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let key = object["key"]?.stringValue else {
            return nil
        }
        self.key = key
        self.sigma = object["sigma"]?.doubleValue ?? 0
    }
}

/// A metric of the separability certificate, as the engine printed it.
struct DiagnosticRow: Identifiable, Sendable, Equatable {
    var metric: String
    var value: String

    var id: String { metric }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let metric = object["metric"]?.stringValue else {
            return nil
        }
        self.metric = metric
        self.value = object["value"]?.stringValue ?? ""
    }
}

/// A meteorology table joined to the working table: what it added, what it covered.
struct MetAttachment: Sendable, Equatable {
    var path: String
    var met: String
    var rows: Int
    var matched: Int
    var coverage: Double
    var added: [String]
    var skipped: [String]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let path = object["path"]?.stringValue else {
            return nil
        }
        self.path = path
        self.met = object["met"]?.stringValue ?? ""
        self.rows = object["rows"]?.intValue ?? 0
        self.matched = object["matched"]?.intValue ?? 0
        self.coverage = object["coverage"]?.doubleValue ?? 0
        self.added = object["added"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.skipped = object["skipped"]?.arrayValue?.compactMap(\.stringValue) ?? []
    }

    var fileName: String { (met as NSString).lastPathComponent }
}

/// Trajectory features joined to the working table: what arrived, row coverage.
struct TrajectoryJoin: Sendable, Equatable {
    var path: String
    var features: String
    var rows: Int
    var matched: Int
    var coverage: Double
    var added: [String]
    var replaced: [String]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let path = object["path"]?.stringValue else {
            return nil
        }
        self.path = path
        self.features = object["features"]?.stringValue ?? ""
        self.rows = object["rows"]?.intValue ?? 0
        self.matched = object["matched"]?.intValue ?? 0
        self.coverage = object["coverage"]?.doubleValue ?? 0
        self.added = object["added"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.replaced = object["replaced"]?.arrayValue?.compactMap(\.stringValue) ?? []
    }

    var fileName: String { (features as NSString).lastPathComponent }
}

/// One number a benchmark scored against its known truth.
struct ScoreRow: Identifiable, Sendable, Equatable {
    var id: String { name }
    var name: String
    var value: Double
}

/// A benchmark's scores.json, as the engine wrote it.
struct BenchmarkScores: Sendable, Equatable {
    var path: String
    var rows: [ScoreRow]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let path = object["path"]?.stringValue,
            let data = object["data"]?.objectValue
        else { return nil }
        self.path = path
        self.rows = data.compactMap { name, raw in
            raw.doubleValue.map { ScoreRow(name: name, value: $0) }
        }.sorted { $0.name < $1.name }
    }
}

/// One group's best method in the world-model benchmark: the family (or the
/// swept interaction strength) and the lowest-NRMSE method with its recovery.
struct WorldBenchBest: Identifiable, Sendable, Equatable, Codable {
    var id: String { group }
    var group: String
    var family: String
    var method: String
    var nrmsePct: Double?
    var eventRecoveryPct: Double?

    init(
        group: String, family: String, method: String, nrmsePct: Double?,
        eventRecoveryPct: Double?
    ) {
        self.group = group
        self.family = family
        self.method = method
        self.nrmsePct = nrmsePct
        self.eventRecoveryPct = eventRecoveryPct
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let group = object["group"]?.stringValue else {
            return nil
        }
        self.group = group
        self.family = object["family"]?.stringValue ?? ""
        self.method = object["method"]?.stringValue ?? ""
        self.nrmsePct = object["nrmse_pct"]?.doubleValue
        self.eventRecoveryPct = object["event_recovery_pct"]?.doubleValue
    }
}

/// A dataset of the analyst's own that a normalisation resampled from.
struct PoolRecord: Sendable, Equatable {    var path: String
    var rows: Int
    /// Rows left out because a resampled variable was missing.
    var dropped = 0
    var start: String?
    var end: String?

    /// The archive's own count of the rows drawn from, when it kept one.
    mutating func adopt(archive metadata: JSONValue) {
        guard let rows = metadata["extra"]?["resample_rows"]?.intValue else { return }
        self.rows = rows
        self.dropped = metadata["extra"]?["resample_rows_dropped"]?.intValue ?? 0
    }
}

/// One normalisation: the engine, the model behind it, what it resampled and from where.
struct NormaliseRecord: Sendable, Equatable {
    var engine: String
    var fit: FitSettings
    /// The saved model it used; nil for DML, which fits its own.
    var modelRun: String?
    var samples: Int
    var variables: [String]
    /// nil when the draws came from the record itself.
    var pool: PoolRecord?
    /// The species columns the Ox engine read, and their unit; nil otherwise.
    var oxO3: String?
    var oxNO2: String?
    /// nil when the table had no NO leg.
    var oxNO: String?
    var oxUnit: String?
    /// The precursors the regime engine conditioned on; nil for the other engines.
    var precursors: [String]?
    /// The integration method the fast track was asked for, when not "auto".
    var integration: String?
    /// The strata the fast track averaged over, when not the engine's default.
    var strata: Int?
    /// The Chronos-2 run's mode ("deweather" or "icn"); nil for the other engines.
    var chronosMethod: String?
    /// The ICN estimate, when the Chronos-2 run was in context.
    var chronosEstimate: String?
}

/// A result file's columns, reduced for drawing.
struct SeriesPayload: Sendable, Equatable, Codable {
    var path: String
    var rows: Int
    var shown: Int
    var x: [String]
    var columns: [String: [Double?]]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let path = object["path"]?.stringValue else {
            return nil
        }
        self.path = path
        self.rows = object["rows"]?.intValue ?? 0
        self.shown = object["shown"]?.intValue ?? 0
        self.x = object["x"]?.arrayValue?.map { $0.stringValue ?? "" } ?? []
        var columns: [String: [Double?]] = [:]
        for (name, raw) in object["columns"]?.objectValue ?? [:] {
            columns[name] = raw.arrayValue?.map { $0.doubleValue }
        }
        self.columns = columns
    }

    /// How many rolling windows the file holds, one `window_NN` column each.
    var windowCount: Int { columns.keys.filter { $0.hasPrefix("window_") }.count }

    /// The series a chart draws, as (x, y) points with missing values dropped.
    func points(_ column: String) -> [ChartPoint] {
        guard let values = columns[column] else { return [] }
        var out: [ChartPoint] = []
        out.reserveCapacity(values.count)
        for (index, value) in values.enumerated() {
            guard let value else { continue }
            let label = index < x.count ? x[index] : ""
            out.append(ChartPoint(label: label, index: index, value: value))
        }
        return out
    }
}

/// One bin of a reliability curve: mean prediction against mean observation,
/// with the observation's 10th-90th percentile spread and the bin's counts.
struct CalibrationPoint: Identifiable, Sendable, Equatable {
    var id: Double { x }
    var x: Double
    var y: Double
    var low: Double
    var high: Double
    var n: Int
    var bias: Double
    var rmse: Double
}

/// The binned reliability of a predictions table, as the bridge returns it.
struct CalibrationPayload: Sendable, Equatable {
    var path: String
    var rows: Int
    var biasMax: Double
    var points: [CalibrationPoint]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let path = object["path"]?.stringValue else {
            return nil
        }
        self.path = path
        self.rows = object["rows"]?.intValue ?? 0
        self.biasMax = object["bias_max"]?.doubleValue ?? 0
        self.points = (object["points"]?.arrayValue ?? []).compactMap { raw in
            guard let bin = raw.objectValue,
                let x = bin["x"]?.doubleValue, let y = bin["y"]?.doubleValue
            else { return nil }
            return CalibrationPoint(
                x: x, y: y,
                low: bin["low"]?.doubleValue ?? y,
                high: bin["high"]?.doubleValue ?? y,
                n: bin["n"]?.intValue ?? 0,
                bias: bin["bias"]?.doubleValue ?? 0,
                rmse: bin["rmse"]?.doubleValue ?? 0)
        }
    }
}

/// One donut-hole sensitivity specification: the radius, the pool it kept
/// and the ATT its refit measured. Codable so a session keeps the numbers
/// beside the result table's path.
struct SCMDonutPoint: Identifiable, Sendable, Equatable, Codable {
    var id: String { spec }
    var spec: String
    var radiusKm: Double
    var att: Double?
    var nDonors: Int
    var nDropped: Int

    init(spec: String, radiusKm: Double, att: Double?, nDonors: Int, nDropped: Int) {
        self.spec = spec
        self.radiusKm = radiusKm
        self.att = att
        self.nDonors = nDonors
        self.nDropped = nDropped
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let spec = object["spec"]?.stringValue else {
            return nil
        }
        self.init(
            spec: spec,
            radiusKm: object["radius_km"]?.doubleValue ?? 0,
            att: object["att"]?.doubleValue,
            nDonors: object["n_donors"]?.intValue ?? 0,
            nDropped: object["n_dropped"]?.intValue ?? 0)
    }
}

/// One point of the HonestDiD sensitivity grid: the identified set and the
/// Imbens–Manski robust confidence interval at one departure magnitude `m`.
struct SCMHonestPoint: Identifiable, Sendable, Equatable, Codable {
    var id: Double { m }
    var m: Double
    var idLow: Double
    var idHigh: Double
    var ciLow: Double
    var ciHigh: Double
    var containsZeroID: Bool
    var containsZeroCI: Bool

    init(
        m: Double, idLow: Double, idHigh: Double, ciLow: Double, ciHigh: Double,
        containsZeroID: Bool, containsZeroCI: Bool
    ) {
        self.m = m
        self.idLow = idLow
        self.idHigh = idHigh
        self.ciLow = ciLow
        self.ciHigh = ciHigh
        self.containsZeroID = containsZeroID
        self.containsZeroCI = containsZeroCI
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let m = object["M"]?.doubleValue else {
            return nil
        }
        self.init(
            m: m,
            idLow: object["id_low"]?.doubleValue ?? 0,
            idHigh: object["id_high"]?.doubleValue ?? 0,
            ciLow: object["ci_low"]?.doubleValue ?? 0,
            ciHigh: object["ci_high"]?.doubleValue ?? 0,
            containsZeroID: object["contains_zero_id"]?.boolValue ?? false,
            containsZeroCI: object["contains_zero_ci"]?.boolValue ?? false)
    }
}

/// One point of the staggered design's pooled event study: the ATT at one
/// event time with its cross-unit permutation interval.
struct StaggeredEventPoint: Identifiable, Sendable, Equatable, Codable {
    var id: Int { eventTime }
    var eventTime: Int
    var att: Double
    var ciLow: Double?
    var ciHigh: Double?
    var pValue: Double?
    var nUnits: Int

    init(
        eventTime: Int, att: Double, ciLow: Double?, ciHigh: Double?, pValue: Double?,
        nUnits: Int
    ) {
        self.eventTime = eventTime
        self.att = att
        self.ciLow = ciLow
        self.ciHigh = ciHigh
        self.pValue = pValue
        self.nUnits = nUnits
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
            let eventTime = object["event_time"]?.intValue,
            let att = object["att"]?.doubleValue
        else { return nil }
        self.init(
            eventTime: eventTime,
            att: att,
            ciLow: object["ci_low"]?.doubleValue,
            ciHigh: object["ci_high"]?.doubleValue,
            pValue: object["p_value"]?.doubleValue,
            nUnits: object["n_units"]?.intValue ?? 0)
    }
}

/// One drawn point of a component: its row in the file, value and timestamp.
struct ComponentPoint: Identifiable, Sendable, Equatable {
    var id: Int { index }
    var index: Int
    var value: Double
    var time: String

    var readout: String {
        let when =
            time.isEmpty
            ? "#\(index)" : String(time.prefix(16)).replacingOccurrences(of: "T", with: " ")
        return "\(when)  ·  \(value.formatted(.number.precision(.significantDigits(1...4))))"
    }
}

/// One component of a decomposition, reduced for drawing. `sigma` is over every row.
struct ComponentSeries: Identifiable, Sendable, Equatable {
    var id: String { name }
    var name: String
    /// `trend`, `component`, `total`, `contribution` or `remainder`.
    var role: String
    var sigma: Double
    /// A level (the trend on its base), not a departure from zero.
    var level: Bool
    /// In row order.
    var points: [ComponentPoint]

    init(
        name: String, role: String, sigma: Double, level: Bool = false,
        points: [ComponentPoint]
    ) {
        self.name = name
        self.role = role
        self.sigma = sigma
        self.level = level
        self.points = points
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let name = object["name"]?.stringValue else {
            return nil
        }
        let index = object["index"]?.arrayValue ?? []
        let values = object["value"]?.arrayValue ?? []
        let time = object["time"]?.arrayValue ?? []
        var points: [ComponentPoint] = []
        for (position, (row, raw)) in zip(index, values).enumerated() {
            guard let row = row.intValue, let number = raw.doubleValue else { continue }
            points.append(
                ComponentPoint(
                    index: row, value: number,
                    time: time.indices.contains(position)
                        ? time[position].stringValue ?? "" : ""))
        }
        self.init(
            name: name, role: object["role"]?.stringValue ?? "component",
            sigma: object["sigma"]?.doubleValue ?? 0,
            level: object["level"]?.boolValue ?? false, points: points)
    }

    /// The drawn point closest to a place on the time axis.
    func nearest(to x: Double) -> ComponentPoint? {
        guard x.isFinite, !points.isEmpty else { return nil }
        var low = 0
        var high = points.count - 1
        while low < high {
            let middle = (low + high) / 2
            if Double(points[middle].index) < x { low = middle + 1 } else { high = middle }
        }
        if low > 0, x - Double(points[low - 1].index) < Double(points[low].index) - x {
            return points[low - 1]
        }
        return points[low]
    }

    /// One y range holding every series given, with zero unless they are all levels,
    /// and a little room above and below.
    static func domain(_ series: [ComponentSeries]) -> ClosedRange<Double> {
        var values = series.flatMap { $0.points.map(\.value) }
        if !series.allSatisfy(\.level) { values.append(0) }
        guard let low = values.min(), let high = values.max() else { return -1...1 }
        let room = high > low ? (high - low) * 0.06 : max(abs(high) * 0.06, 1)
        return (low - room)...(high + room)
    }
}

/// A component's mean and quartiles by hour of day or day of week (0 is Monday).
struct ComponentCycle: Identifiable, Sendable, Equatable {
    var id: String { name }
    var name: String
    var sigma: Double
    var bins: [Int]
    var mean: [Double]
    var low: [Double]
    var high: [Double]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let name = object["name"]?.stringValue else {
            return nil
        }
        let numbers = { (key: String) in
            object[key]?.arrayValue?.compactMap(\.doubleValue) ?? []
        }
        self.name = name
        self.sigma = object["sigma"]?.doubleValue ?? 0
        self.bins = object["bins"]?.arrayValue?.compactMap(\.intValue) ?? []
        self.mean = numbers("mean")
        self.low = numbers("low")
        self.high = numbers("high")
        guard !bins.isEmpty, mean.count == bins.count, low.count == bins.count,
            high.count == bins.count
        else { return nil }
    }

    func nearestBin(to x: Double) -> Int? {
        bins.min { abs(Double($0) - x) < abs(Double($1) - x) }
    }
}

/// A decomposition file by component.
struct ComponentPayload: Sendable, Equatable {
    /// How many contributions have a panel before anyone chooses.
    static let defaultPanels = 5

    var path: String
    /// `emission`, `meteorology` or `none`.
    var kind: String
    var rows: Int
    /// The trend and the annual cycle are nearly collinear: read their sum.
    var confounded: Bool
    var components: [ComponentSeries]
    var cycles: [ComponentCycle]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let path = object["path"]?.stringValue else {
            return nil
        }
        self.path = path
        self.kind = object["kind"]?.stringValue ?? "none"
        self.rows = object["rows"]?.intValue ?? 0
        self.confounded = object["confounded"]?.boolValue ?? false
        self.components = object["components"]?.arrayValue?.compactMap { ComponentSeries($0) } ?? []
        self.cycles = object["cycles"]?.arrayValue?.compactMap { ComponentCycle($0) } ?? []
    }

    /// Every influence, largest spread first. A remainder that never moves (the
    /// world model's) says nothing and is left out.
    var ranked: [ComponentSeries] {
        let scale = components.map(\.sigma).max() ?? 0
        return components
            .filter {
                $0.role == "contribution"
                    || ($0.role == "remainder" && $0.sigma > scale * 1e-6)
            }
            .sorted { $0.sigma > $1.sigma }
    }

    var defaultSelection: Set<String> {
        Set(
            components.filter { $0.role == "contribution" }.prefix(Self.defaultPanels)
                .map(\.name))
    }
}

/// One drawn point. `index` is its position in the file, so a chart keeps the
/// spacing even where timestamps are missing.
struct ChartPoint: Identifiable, Sendable, Equatable {
    var id: Int { index }
    var label: String
    var index: Int
    var value: Double
}


/// One cell of the polar binning: a direction sector and a speed band.
struct PolarCell: Sendable, Identifiable, Equatable {
    var id: String { "\(sector)#\(band)" }
    var sector: Int
    var direction: Double
    var band: Int
    var speed: Double
    var mean: Double?
    var count: Int

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
              let sector = object["sector"]?.intValue,
              let band = object["speed_band"]?.intValue
        else { return nil }
        self.sector = sector
        self.band = band
        self.direction = object["direction"]?.doubleValue ?? 0
        self.speed = object["speed"]?.doubleValue ?? 0
        self.mean = object["mean"]?.doubleValue
        self.count = object["n"]?.intValue ?? 0
    }
}

struct PolarPayload: Sendable, Equatable {
    var cells: [PolarCell]
    var sectors: Int
    var speedEdges: [Double]
    /// The wind columns the bridge used, and whether it made them from u10/v10.
    var wsCol: String?
    var wdCol: String?
    var derived: Bool

    init?(_ value: JSONValue) {
        guard let object = value.objectValue else { return nil }
        self.cells = object["cells"]?.arrayValue?.compactMap(PolarCell.init) ?? []
        self.sectors = object["sectors"]?.intValue ?? 16
        self.speedEdges = object["speed_edges"]?.arrayValue?.compactMap(\.doubleValue) ?? []
        self.wsCol = object["ws_col"]?.stringValue
        self.wdCol = object["wd_col"]?.stringValue
        self.derived = object["derived"]?.boolValue ?? false
    }

    /// The range of the cell means, for the colour scale.
    var meanRange: ClosedRange<Double>? {
        let means = cells.compactMap(\.mean)
        guard let low = means.min(), let high = means.max() else { return nil }
        return low...high
    }
}

/// The Data tab's three-panel wind view: a wind rose, a pollution rose and the
/// polar plot, from one read of the table (the Qt page's trio).
struct WindViewPayload: Sendable, Equatable {
    /// One rose: the percent of rows in each direction sector, each sector cut
    /// into the values' classes. `edges` are the finite class breaks; the
    /// class after the last edge is open-ended.
    struct Rose: Sendable, Equatable {
        var sectors: Int
        var edges: [Double]
        var share: [[Double]]
    }

    var hasWind: Bool
    var wsCol: String?
    var wdCol: String?
    var derived: Bool
    var valueCol: String?
    var speed: Rose?
    var pollution: Rose?
    var polar: PolarPayload?

    init(_ value: JSONValue) {
        let object = value.objectValue ?? [:]
        self.hasWind = object["has_wind"]?.boolValue ?? false
        self.wsCol = object["ws_col"]?.stringValue
        self.wdCol = object["wd_col"]?.stringValue
        self.derived = object["derived"]?.boolValue ?? false
        self.valueCol = object["value_col"]?.stringValue
        func rose(_ key: String) -> Rose? {
            guard let part = object[key]?.objectValue else { return nil }
            let edges = (part["edges"]?.arrayValue ?? []).compactMap(\.doubleValue)
            let share = (part["share"]?.arrayValue ?? []).compactMap { row in
                row.arrayValue?.compactMap(\.doubleValue)
            }
            guard !share.isEmpty else { return nil }
            return Rose(
                sectors: part["sectors"]?.intValue ?? share.count,
                edges: edges, share: share)
        }
        self.speed = rose("speed")
        self.pollution = rose("pollution")
        self.polar = object["polar"].flatMap(PolarPayload.init)
    }
}

/// The trend test's headline numbers, beside the engine's own text.
struct TrendNumbers: Sendable, Equatable {
    var column: String
    var slopePerYear: Double?
    var pValue: Double?
    var autocorrelated: Bool
    /// The 95 % interval of the slope per year.
    var low: Double?
    var high: Double?
    /// Whether that interval is the block bootstrap's rather than Theil–Sen's.
    var bootstrapped: Bool

    init?(_ value: JSONValue, column: String) {
        guard let object = value.objectValue else { return nil }
        self.column = column
        self.slopePerYear = object["slope_per_year"]?.doubleValue
        self.pValue = object["p_value"]?.doubleValue
        self.autocorrelated = object["autocorrelated"]?.boolValue ?? false
        self.low = object["ci_low_per_year"]?.doubleValue
        self.high = object["ci_high_per_year"]?.doubleValue
        self.bootstrapped = object["ci_source"]?.stringValue == "bootstrap"
    }
}

/// One variable's partial dependence: the model's mean prediction as it is moved, and
/// the spread of the predictions across rows.
struct PDPCurve: Identifiable, Sendable, Equatable, Codable {
    var id: String { variable }
    var variable: String
    var x: [Double]
    var mean: [Double]
    var std: [Double]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
              let variable = object["variable"]?.stringValue,
              let xs = object["x"]?.arrayValue,
              let means = object["mean"]?.arrayValue
        else { return nil }
        let stds = object["std"]?.arrayValue ?? []
        var x: [Double] = []
        var mean: [Double] = []
        var std: [Double] = []
        // A grid point without a number is left out, with its partners.
        for (index, pair) in zip(xs, means).enumerated() {
            guard let at = pair.0.doubleValue, let response = pair.1.doubleValue else { continue }
            x.append(at)
            mean.append(response)
            std.append(stds.indices.contains(index) ? stds[index].doubleValue ?? 0 : 0)
        }
        guard !x.isEmpty else { return nil }
        self.variable = variable
        self.x = x
        self.mean = mean
        self.std = std
    }

    var xDomain: ClosedRange<Double> {
        let low = x.min() ?? 0
        let high = x.max() ?? 1
        return low < high ? low...high : (low - 1)...(high + 1)
    }

    func nearestIndex(to value: Double) -> Int? {
        x.indices.min { abs(x[$0] - value) < abs(x[$1] - value) }
    }

    /// One y range for every panel, covering each mean and its spread.
    static func sharedDomain(_ curves: [PDPCurve]) -> ClosedRange<Double> {
        let lows = curves.flatMap { curve in zip(curve.mean, curve.std).map { $0 - $1 } }
        let highs = curves.flatMap { curve in zip(curve.mean, curve.std).map { $0 + $1 } }
        guard let low = lows.min(), let high = highs.max() else { return 0...1 }
        let pad = max((high - low) * 0.04, 1e-9)
        return (low - pad)...(high + pad)
    }
}

/// One variable's share of the forecast-patch attention, by role.
struct AttentionShare: Identifiable, Sendable, Equatable, Codable {
    var id: String { variable }
    var variable: String
    var role: String
    var attention: Double
    var share: Double
    var contextAttention: Double

    init(
        variable: String, role: String, attention: Double, share: Double,
        contextAttention: Double
    ) {
        self.variable = variable
        self.role = role
        self.attention = attention
        self.share = share
        self.contextAttention = contextAttention
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
              let variable = object["variable"]?.stringValue,
              let share = object["share"]?.doubleValue
        else { return nil }
        self.variable = variable
        self.role = object["role"]?.stringValue ?? ""
        self.attention = object["attention"]?.doubleValue ?? 0
        self.share = share
        self.contextAttention = object["context_attention"]?.doubleValue ?? 0
    }
}


/// One site in the embedding projection: its two components, and the
/// analyst's grouping label when the pooled table carried one.
struct EmbedPoint: Identifiable, Sendable, Equatable, Codable {
    var id: String { site }
    var site: String
    var x: Double
    var y: Double
    var group: String?

    init(site: String, x: Double, y: Double, group: String?) {
        self.site = site
        self.x = x
        self.y = y
        self.group = group
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
              let site = object["site"]?.stringValue,
              let x = object["x"]?.doubleValue,
              let y = object["y"]?.doubleValue
        else { return nil }
        self.site = site
        self.x = x
        self.y = y
        self.group = object["group"]?.stringValue
    }
}

/// One site of a network fit: its share of normalised variance.
struct NetworkSite: Sendable, Identifiable, Equatable {
    var id: String { site }
    var site: String
    var regionalShare: Double
    var regionalVariance: Double?
    var localVariance: Double?
}

struct NetworkPayload: Sendable, Equatable {
    var sites: [NetworkSite]
    var varianceRatio: Double?

    init?(_ value: JSONValue) {
        guard let object = value.objectValue else { return nil }
        self.sites = (object["sites"]?.arrayValue ?? []).compactMap { raw in
            guard let site = raw["site"]?.stringValue,
                  let share = raw["regional_share"]?.doubleValue
            else { return nil }
            return NetworkSite(
                site: site, regionalShare: share,
                regionalVariance: raw["regional_var"]?.doubleValue,
                localVariance: raw["local_var"]?.doubleValue)
        }
        self.varianceRatio = object["variance_ratio"]?.doubleValue
    }
}


/// One air-mass cluster: its share of the trajectories and the mean path
/// properties the engine measured for it.
struct ClusterRow: Sendable, Equatable, Identifiable {
    var id: Int { cluster }
    var cluster: Int
    var trajectories: Int
    var freq: Double
    var distanceKm: Double?
    var inflowDeg: Double?
    var heightM: Double?
    var targetMean: Double?
    var targetP90: Double?
}

/// The engine's `cluster_summary.csv`, read through the bridge's `series` handler.
struct ClusterSummaryPayload: Sendable, Equatable {
    var rows: [ClusterRow]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
              let columns = object["columns"]?.objectValue,
              let clusters = columns["cluster"]?.arrayValue,
              let counts = columns["n_trajectories"]?.arrayValue
        else { return nil }
        func number(_ name: String, _ index: Int) -> Double? {
            guard let values = columns[name]?.arrayValue, index < values.count else { return nil }
            return values[index].doubleValue
        }
        var rows: [ClusterRow] = []
        for (index, raw) in clusters.enumerated() {
            guard index < counts.count, let cluster = raw.intValue,
                  let count = counts[index].intValue
            else { continue }
            rows.append(
                ClusterRow(
                    cluster: cluster, trajectories: count, freq: number("freq", index) ?? 0,
                    distanceKm: number("mean_dist_km", index),
                    inflowDeg: number("mean_inflow_deg", index),
                    heightM: number("mean_height_m", index),
                    targetMean: number("target_mean", index),
                    targetP90: number("target_p90", index)))
        }
        self.rows = rows.sorted { $0.cluster < $1.cluster }
    }

    var totalTrajectories: Int { rows.reduce(0) { $0 + $1.trajectories } }
    var hasTarget: Bool { rows.contains { $0.targetMean != nil } }
}

/// One point of a cluster's mean back-trajectory in tangent-plane geographic
/// coordinates.
struct ClusterPathPoint: Sendable, Equatable, Identifiable {
    var id: Int { index }
    var index: Int
    var lon: Double
    var lat: Double
}

/// A cluster's mean path, ordered from the receptor back to the air's origin.
struct ClusterPath: Sendable, Equatable, Identifiable {
    var id: Int { cluster }
    var cluster: Int
    var points: [ClusterPathPoint]
}

/// The engine's `cluster_centroids.csv`, grouped into one path per cluster.
struct ClusterCentroidPayload: Sendable, Equatable {
    var paths: [ClusterPath]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue,
              let columns = object["columns"]?.objectValue,
              let clusters = columns["cluster"]?.arrayValue,
              let lons = columns["lon"]?.arrayValue,
              let lats = columns["lat"]?.arrayValue
        else { return nil }
        var grouped: [Int: [ClusterPathPoint]] = [:]
        for (index, raw) in clusters.enumerated() {
            guard index < lons.count, index < lats.count,
                  let cluster = raw.intValue,
                  let lon = lons[index].doubleValue, let lat = lats[index].doubleValue
            else { continue }
            grouped[cluster, default: []].append(
                ClusterPathPoint(index: index, lon: lon, lat: lat))
        }
        self.paths = grouped.keys.sorted().map { cluster in
            ClusterPath(
                cluster: cluster,
                points: (grouped[cluster] ?? []).sorted { $0.index < $1.index })
        }
    }
}

/// The `screen-aq` summary: how many rows each QA/QC check flagged.
struct ScreenSummary: Sendable, Equatable {
    var rows: Int
    var clean: Int
    var counts: [String: Int]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue else { return nil }
        self.rows = object["n_rows"]?.intValue ?? 0
        self.clean = object["n_clean"]?.intValue ?? 0
        var counts: [String: Int] = [:]
        for (key, raw) in object["counts"]?.objectValue ?? [:] {
            if let count = raw.intValue { counts[key] = count }
        }
        self.counts = counts
    }

    func count(_ flag: String) -> Int { counts[flag] ?? 0 }
}

/// One point of a lag curve (ACF, PACF or CCF).
struct LagPoint: Sendable, Equatable, Identifiable {
    var id: Double { lag }
    var lag: Double
    var value: Double

    /// The bridge's `series` reply for a `{lag, value}` CSV.
    static func decode(_ value: JSONValue?) -> [LagPoint] {
        guard let object = value?.objectValue,
              let columns = object["columns"]?.objectValue,
              let lags = columns["lag"]?.arrayValue,
              let values = columns["value"]?.arrayValue
        else { return [] }
        var out: [LagPoint] = []
        for (index, raw) in lags.enumerated() {
            guard index < values.count, let lag = raw.doubleValue,
                  let value = values[index].doubleValue
            else { continue }
            out.append(LagPoint(lag: lag, value: value))
        }
        return out
    }
}

/// The `lag` command's summary: the significance band and its suggested lags.
struct LagSummary: Sendable, Equatable {
    var target: String
    var driver: String?
    var n: Int
    var band: Double
    var targetARLags: [Int]
    var driverLags: [Int]
    var peakLag: Int?
    var prewhitened: Bool

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let target = object["target"]?.stringValue
        else { return nil }
        self.target = target
        self.driver = object["driver"]?.stringValue
        self.n = object["n"]?.intValue ?? 0
        self.band = object["band"]?.doubleValue ?? 0
        self.targetARLags = object["target_ar_lags"]?.arrayValue?.compactMap(\.intValue) ?? []
        self.driverLags = object["driver_lags"]?.arrayValue?.compactMap(\.intValue) ?? []
        self.peakLag = object["peak_lag"]?.intValue
        self.prewhitened = object["prewhitened"]?.boolValue ?? false
    }
}

/// One model an agent offers, with what a server's catalogue says about it.
struct AssistantModel: Sendable, Equatable, Identifiable, Hashable {
    var id: String { name }
    /// `provider:model`, or `cli:agent:model`.
    var name: String
    var label: String
    /// Where a server's catalogue lists the model from (its size, its quantisation).
    var detail: String?
    /// Whether the address the model lives behind still answers; nil where unknown.
    var alive: Bool?
    /// "auto" is offered first when the model takes an effort at all.
    var efforts: [String]

    init(name: String, label: String? = nil, detail: String? = nil, alive: Bool? = nil,
         efforts: [String] = []) {
        self.name = name
        self.label = label ?? name
        self.detail = detail
        self.alive = alive
        self.efforts = efforts
    }

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let name = object["name"]?.stringValue else {
            return nil
        }
        self.name = name
        self.label = object["label"]?.stringValue ?? name
        self.detail = object["detail"]?.stringValue
        self.alive = object["alive"]?.boolValue
        self.efforts = object["efforts"]?.arrayValue?.compactMap(\.stringValue) ?? []
    }
}

/// An agent the assistant can be pointed at, as the engine lists it.
struct AssistantProvider: Identifiable, Sendable, Equatable, Hashable {
    var id: String
    var label: String
    /// "api", "local", "hpc" (an hpc-agent forward) or "cli" (a command-line agent).
    var kind: String
    var models: [AssistantModel]
    /// Whether the provider's key variable is set; the key itself is never sent.
    var keySet: Bool
    /// For a command-line agent: whether its binary is on this machine.
    var installed: Bool = true
    /// What the payload says about the key, where it says more than `key_set`.
    var needsKey: Bool?
    var hasKey: Bool?
    /// The environment variable that holds the key, when the provider names one.
    var keyEnv: String?
    var custom: Bool?
    var address: String?
    var savedAddress: String?
    var hpc: Bool?
    var defaultModel: String?
    var baseURL: String?

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let id = object["id"]?.stringValue else {
            return nil
        }
        self.id = id
        self.label = object["label"]?.stringValue ?? id
        self.kind = object["kind"]?.stringValue ?? "api"
        self.models = (object["models"]?.arrayValue ?? []).compactMap { AssistantModel($0) }
        self.keySet = object["key_set"]?.boolValue ?? false
        self.needsKey = object["needs_key"]?.boolValue
        self.hasKey = object["has_key"]?.boolValue
        self.keyEnv = object["key_env"]?.stringValue
        self.custom = object["custom"]?.boolValue
        self.address = object["address"]?.stringValue
        self.savedAddress = object["saved_address"]?.stringValue
        self.hpc = object["hpc"]?.boolValue
        self.defaultModel = object["default_model"]?.stringValue
        self.baseURL = object["base_url"]?.stringValue
    }

    init(id: String, label: String, kind: String, models: [AssistantModel], keySet: Bool,
         installed: Bool = true, needsKey: Bool? = nil, hasKey: Bool? = nil,
         keyEnv: String? = nil, custom: Bool? = nil, address: String? = nil,
         savedAddress: String? = nil, hpc: Bool? = nil, defaultModel: String? = nil,
         baseURL: String? = nil) {
        self.id = id
        self.label = label
        self.kind = kind
        self.models = models
        self.keySet = keySet
        self.installed = installed
        self.needsKey = needsKey
        self.hasKey = hasKey
        self.keyEnv = keyEnv
        self.custom = custom
        self.address = address
        self.savedAddress = savedAddress
        self.hpc = hpc
        self.defaultModel = defaultModel
        self.baseURL = baseURL
    }

    var isCLI: Bool { kind == "cli" }
    /// A server whose catalogue is read from `/v1/models` or a cluster's forwards.
    var isServer: Bool { kind != "cli" }
    /// An hpc-agent forward: its address is found at each message, never saved.
    var isForwarded: Bool { kind == "hpc" || hpc == true }
    var hasStoredKey: Bool { hasKey == true || keySet == true }
    /// A key the provider needs and does not have. A local server names none.
    var keyNeeded: Bool {
        if let needsKey { return needsKey }
        if kind == "local" { return false }
        return keyEnv?.isEmpty == false
    }
    /// The model chosen when none is saved: the payload's own, else the first offered.
    var defaultModelName: String {
        if let defaultModel, !defaultModel.isEmpty { return defaultModel }
        return models.first?.name ?? ""
    }
}

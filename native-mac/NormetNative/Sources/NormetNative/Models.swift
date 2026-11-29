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

struct TableSummary: Sendable, Equatable {
    var source: String
    var rows: Int
    var columns: [String]
    var start: String?
    var end: String?
    var fields: [FieldSummary]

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
        self.fields = object["fields"]?.arrayValue?.compactMap(FieldSummary.init) ?? []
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
    var elapsed: Double
    var folder: String
    var files: [String]
    var tail: String

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let id = object["id"]?.stringValue else { return nil }
        self.id = id
        self.state = object["state"]?.stringValue ?? "unknown"
        self.label = object["label"]?.stringValue ?? ""
        self.command = object["command"]?.stringValue ?? ""
        self.elapsed = object["elapsed"]?.doubleValue ?? 0
        self.folder = object["folder"]?.stringValue ?? ""
        self.files = object["files"]?.arrayValue?.compactMap(\.stringValue) ?? []
        self.tail = object["tail"]?.stringValue ?? ""
    }

    var isFinished: Bool { state == "done" || state == "failed" }
    var outputPath: String? {
        files.first { $0.hasSuffix(".csv") }
    }
}

/// A result file's columns, reduced for drawing.
struct SeriesPayload: Sendable, Equatable {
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

    init?(_ value: JSONValue) {
        guard let object = value.objectValue else { return nil }
        self.cells = object["cells"]?.arrayValue?.compactMap(PolarCell.init) ?? []
    }
}


/// One site of a network fit: its share of de-weathered variance.
struct NetworkSite: Sendable, Identifiable, Equatable {
    var id: String { site }
    var site: String
    var regionalShare: Double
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
            return NetworkSite(site: site, regionalShare: share)
        }
        self.varianceRatio = object["variance_ratio"]?.doubleValue
    }
}


/// One model an agent offers, with the efforts it accepts.
struct AssistantModel: Sendable, Equatable, Identifiable {
    var id: String { name }
    /// `provider:model`, or `cli:agent:model`.
    var name: String
    var label: String
    /// "auto" is offered first when the model takes an effort at all.
    var efforts: [String]

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let name = object["name"]?.stringValue else {
            return nil
        }
        self.name = name
        self.label = object["label"]?.stringValue ?? name
        self.efforts = object["efforts"]?.arrayValue?.compactMap(\.stringValue) ?? []
    }
}

/// An agent the assistant can be pointed at, as the engine lists it.
struct AssistantProvider: Identifiable, Sendable, Equatable {
    var id: String
    var label: String
    /// "api", "local", "hpc" (an hpc-agent forward) or "cli" (a command-line agent).
    var kind: String
    var models: [AssistantModel]
    /// Whether the provider's key variable is set; the key itself is never sent.
    var keySet: Bool
    /// For a command-line agent: whether its binary is on this machine.
    var installed: Bool = true

    init?(_ value: JSONValue) {
        guard let object = value.objectValue, let id = object["id"]?.stringValue else {
            return nil
        }
        self.id = id
        self.label = object["label"]?.stringValue ?? id
        self.kind = object["kind"]?.stringValue ?? "api"
        self.models = (object["models"]?.arrayValue ?? []).compactMap(AssistantModel.init)
        self.keySet = object["key_set"]?.boolValue ?? false
    }

    init(id: String, label: String, kind: String, models: [AssistantModel], keySet: Bool,
         installed: Bool = true) {
        self.id = id
        self.label = label
        self.kind = kind
        self.models = models
        self.keySet = keySet
        self.installed = installed
    }
}

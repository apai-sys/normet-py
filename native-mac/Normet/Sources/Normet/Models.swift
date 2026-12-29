import Foundation

/// Untyped JSON payload used across bridge RPC requests and replies.
enum JSONValue: Codable, Hashable, Sendable {
    case null, bool(Bool), int(Int), double(Double), string(String), array([JSONValue]), object([String: JSONValue])

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Int.self) { self = .int(v) }
        else if let v = try? c.decode(Double.self) { self = .double(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([JSONValue].self) { self = .array(v) }
        else if let v = try? c.decode([String: JSONValue].self) { self = .object(v) }
        else { throw DecodingError.dataCorruptedError(in: c, debugDescription: "not a JSON value") }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case let .bool(v): try c.encode(v); case let .int(v): try c.encode(v)
        case let .double(v): try c.encode(v); case let .string(v): try c.encode(v)
        case let .array(v): try c.encode(v); case let .object(v): try c.encode(v)
        }
    }

    subscript(key: String) -> JSONValue? { if case let .object(o) = self { o[key] } else { nil } }
    var stringValue: String? {
        switch self { case let .string(v): v; case let .int(v): String(v); case let .double(v): String(v); default: nil }
    }
    var boolValue: Bool? { if case let .bool(v) = self { v } else { nil } }
    var intValue: Int? { switch self { case let .int(v): v; case let .double(v): Int(v); default: nil } }
    var doubleValue: Double? { switch self { case let .double(v): v; case let .int(v): Double(v); default: nil } }
    var arrayValue: [JSONValue]? { if case let .array(v) = self { v } else { nil } }
    var objectValue: [String: JSONValue]? { if case let .object(v) = self { v } else { nil } }

    static func optional(_ v: String?) -> JSONValue { v.map { .string($0) } ?? .null }
    static func optional(_ v: Int?) -> JSONValue { v.map { .int($0) } ?? .null }
    static func optional(_ v: Double?) -> JSONValue { v.map { .double($0) } ?? .null }

    func s(_ k: String) -> String? { self[k]?.stringValue }
    func s(_ k: String, _ d: String) -> String { self[k]?.stringValue ?? d }
    func i(_ k: String) -> Int? { self[k]?.intValue }
    func i(_ k: String, _ d: Int) -> Int { self[k]?.intValue ?? d }
    func d(_ k: String) -> Double? { self[k]?.doubleValue }
    func d(_ k: String, _ f: Double) -> Double { self[k]?.doubleValue ?? f }
    func b(_ k: String) -> Bool? { self[k]?.boolValue }
    func b(_ k: String, _ f: Bool) -> Bool { self[k]?.boolValue ?? f }
    func arr(_ k: String) -> [JSONValue] { self[k]?.arrayValue ?? [] }
    func strs(_ k: String) -> [String] { arr(k).compactMap(\.stringValue) }
    func list<T>(_ k: String, _ make: (JSONValue) -> T?) -> [T] { arr(k).compactMap(make) }
    func table(_ k: String = "table") -> TableSummary? { self[k].flatMap { $0 == .null ? nil : TableSummary($0) } }
    func series(_ k: String = "series") -> SeriesPayload? { self[k].flatMap { $0 == .null ? nil : SeriesPayload($0) } }
}

extension Dictionary where Key == String, Value == JSONValue {
    func s(_ k: String) -> String? { self[k]?.stringValue }
    func s(_ k: String, _ d: String) -> String { self[k]?.stringValue ?? d }
    func i(_ k: String) -> Int? { self[k]?.intValue }
    func i(_ k: String, _ d: Int) -> Int { self[k]?.intValue ?? d }
    func d(_ k: String) -> Double? { self[k]?.doubleValue }
    func d(_ k: String, _ f: Double) -> Double { self[k]?.doubleValue ?? f }
    func b(_ k: String) -> Bool? { self[k]?.boolValue }
    func b(_ k: String, _ f: Bool) -> Bool { self[k]?.boolValue ?? f }
    func arr(_ k: String) -> [JSONValue] { self[k]?.arrayValue ?? [] }
    func strs(_ k: String) -> [String] { arr(k).compactMap(\.stringValue) }
    func dbls(_ k: String) -> [Double] { arr(k).compactMap(\.doubleValue) }
    func optDbls(_ k: String) -> [Double?] { arr(k).map(\.doubleValue) }
    func ints(_ k: String) -> [Int] { arr(k).compactMap(\.intValue) }
    func objs(_ k: String) -> [[String: JSONValue]] { arr(k).compactMap(\.objectValue) }
}

// MARK: - Bridge payloads

struct EngineInfo: Sendable, Equatable { var version, python, repo, jobs: String; var commands: [String] }
extension EngineInfo {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let v = o.s("version"), let r = o.s("repo") else { return nil }
        self.init(version: v, python: o.s("python", ""), repo: r, jobs: o.s("jobs", ""), commands: o.strs("commands"))
    }
}

struct ExampleTable: Sendable, Identifiable, Equatable { var id: String { key }; var key, title, about: String }
extension ExampleTable {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let k = o.s("key") else { return nil }
        self.init(key: k, title: o.s("title", k), about: o.s("about", ""))
    }
}

struct FieldSummary: Sendable, Identifiable, Equatable {
    var id: String { name }; var name: String; var numeric: Bool; var role: String; var missing: Int; var minimum, maximum: Double?
}
extension FieldSummary {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let n = o.s("name") else { return nil }
        self.init(name: n, numeric: o.b("numeric", false), role: o.s("role", "other"), missing: o.i("missing", 0), minimum: o.d("min"), maximum: o.d("max"))
    }
}

struct CycleSeries: Sendable, Equatable, Identifiable { var name: String; var mean, low, high: [Double?]; var id: String { name } }
extension CycleSeries {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let n = o.s("name") else { return nil }
        self.init(name: n, mean: o.optDbls("mean"), low: o.optDbls("low"), high: o.optDbls("high"))
    }
}

struct CycleProfile: Sendable, Equatable, Identifiable { var cycle, label: String; var x: [String]; var series: [CycleSeries]; var id: String { cycle } }
extension CycleProfile {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let c = o.s("cycle") else { return nil }
        self.init(cycle: c, label: o.s("label", c), x: o.strs("x"), series: o.arr("series").compactMap(CycleSeries.init))
    }
}

struct ColumnStats: Sendable, Equatable, Identifiable {
    var name: String; var values: Int; var missingPct: Double; var numeric: Bool
    var mean, sd, minimum, q25, median, q75, maximum: Double?; var id: String { name }
}
extension ColumnStats {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let n = o.s("name") else { return nil }
        self.init(name: n, values: o.i("values", 0), missingPct: o.d("missing_pct", 0), numeric: o.b("numeric", false),
                  mean: o.d("mean"), sd: o.d("sd"), minimum: o.d("min"), q25: o.d("q25"), median: o.d("median"), q75: o.d("q75"), maximum: o.d("max"))
    }
}

struct TableSummary: Sendable, Equatable {
    var source: String; var rows: Int; var columns: [String]; var start, end: String?
    var step: [String]; var fields: [FieldSummary]; var preview: [[String: JSONValue]]
    var numericFields: [FieldSummary] { fields.filter(\.numeric) }
    var targetFields: [FieldSummary] { numericFields.filter { $0.role == "target" } }
    var metFields: [FieldSummary] { numericFields.filter { $0.role == "met" } }
}
extension TableSummary {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let rows = o.i("rows") else { return nil }
        let span = o.strs("span")
        self.init(source: o.s("source", ""), rows: rows, columns: o.strs("columns"),
                  start: span.count == 2 ? span[0] : nil, end: span.count == 2 ? span[1] : nil,
                  step: o.strs("step"), fields: o.arr("fields").compactMap(FieldSummary.init), preview: o.objs("preview"))
    }
}

struct JobStatus: Sendable, Identifiable, Equatable {
    var id, state, label, command: String; var elapsed: Double?; var folder: String; var files: [String]; var tail: String
    var isFinished: Bool { state == "done" || state == "failed" || state == "cancelled" }
    var outputPath: String? { files.first { $0.hasSuffix(".csv") } }
}
extension JobStatus {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let id = o.s("id") else { return nil }
        self.init(id: id, state: o.s("state", "unknown"), label: o.s("label", ""), command: o.s("command", ""),
                  elapsed: o.d("elapsed"), folder: o.s("folder", ""), files: o.strs("files"), tail: o.s("tail", ""))
    }
}

struct FitSettings: Sendable, Equatable {
    var table, target: String; var covariates, timeVariables: [String]; var backend: String
    var split = SplitSettings(); var modelConfig: [String: JSONValue] = [:]
    static let worldModel = "world_model"
    var isWorldModel: Bool { backend == Self.worldModel }
    var predictors: [String] { covariates + timeVariables }
    func summary(_ language: Language) -> String {
        if isWorldModel { return language.text("World model (fast track)", "世界模型（快轨）") }
        let name = backend == "flaml" ? "FLAML" : "LightGBM"
        let coresPart = split.cores > 0 ? language.text(" · \(split.cores) cores", " · \(split.cores) 核") : ""
        guard let trials = modelConfig[backend == "flaml" ? "max_iter" : "n_trials"]?.intValue else { return name + coresPart }
        return language.text("\(name) · \(trials) trials", "\(name) · 搜索 \(trials) 次") + coresPart
    }
    private var coresOptions: [String] { (!isWorldModel && split.cores > 0) ? ["--n-cores", String(split.cores)] : [] }
    var options: [String] { ["--backend", backend, "--split-method", split.method, "--train-fraction", String(split.trainFraction), "--seed", String(split.seed)] + coresOptions + modelConfigOptions }
    var doAllTreeOptions: [String] { ["--tree-backend", backend, "--split-method", split.method, "--train-fraction", String(split.trainFraction), "--seed", String(split.seed)] + coresOptions + modelConfigOptions }
    var cvOptions: [String] { ["--backend", backend] + modelConfigOptions + ["--seed", String(split.seed)] + coresOptions }
    var modelConfigOptions: [String] {
        let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys]
        guard !modelConfig.isEmpty, let data = try? enc.encode(JSONValue.object(modelConfig)) else { return [] }
        return ["--model-config", String(decoding: data, as: UTF8.self)]
    }
}

struct TrainedModel: Sendable, Equatable { var runPath: String; var settings: FitSettings; var tableRevision: Int = 0 }

struct FitStatistic: Sendable, Equatable, Identifiable { var id: String { split }; var split: String; var rows: Int?; var r2, rmse, bias: Double? }
extension FitStatistic {
    init?(_ r: [String: JSONValue]) {
        guard let s = r.s("set") else { return nil }
        self.init(split: s, rows: r.i("n"), r2: r.d("R2"), rmse: r.d("RMSE"), bias: r.d("MB"))
    }
}

struct ExclusionSpan: Identifiable, Sendable, Equatable {
    var start, end: String; var id: String { "\(start)/\(end)" }
    init?(start: String, end: String) { self.start = start; self.end = end }
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let s = o.s("start"), let e = o.s("end") else { return nil }
        self.init(start: s, end: e)
    }
    var text: String {
        let f = String(start.prefix(16)).replacingOccurrences(of: "T", with: " ")
        let t = String(end.prefix(16)).replacingOccurrences(of: "T", with: " ")
        guard !f.isEmpty, !t.isEmpty else { return "\(start) .. \(end)" }
        return f == t ? f : "\(f) .. \(t)"
    }
}

struct FeatureAddition: Sendable, Equatable { var path: String; var added: [String]; var rows: Int }
extension FeatureAddition {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let p = o.s("path") else { return nil }
        self.init(path: p, added: o.strs("added"), rows: o.i("rows", 0))
    }
}

struct TrendSegment: Identifiable, Sendable, Equatable {
    var start, end: String; var n: Int; var slopePerYear: Double?; var slope, ciLow, ciHigh: Double
    var id: String { "\(start)/\(end)" }
    var text: String { let f = String(start.prefix(10)), t = String(end.prefix(10)); return f == t ? f : "\(f) … \(t)" }
}
extension TrendSegment {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let s = o.s("start"), let e = o.s("end") else { return nil }
        self.init(start: s, end: e, n: o.i("n", 0), slopePerYear: o.d("slope_per_year"), slope: o.d("slope", .nan), ciLow: o.d("ci_low", .nan), ciHigh: o.d("ci_high", .nan))
    }
}

struct MultiscaleBand: Identifiable, Sendable, Equatable { var key: String; var sigma: Double; var id: String { key } }
extension MultiscaleBand {
    init?(_ value: JSONValue) { guard let o = value.objectValue, let k = o.s("key") else { return nil }; self.init(key: k, sigma: o.d("sigma", 0)) }
}

struct DiagnosticRow: Identifiable, Sendable, Equatable { var metric, value: String; var id: String { metric } }
extension DiagnosticRow {
    init?(_ value: JSONValue) { guard let o = value.objectValue, let m = o.s("metric") else { return nil }; self.init(metric: m, value: o.s("value", "")) }
}

struct MetAttachment: Sendable, Equatable {
    var path, met: String; var rows, matched: Int; var coverage: Double; var added, skipped: [String]
    var fileName: String { (met as NSString).lastPathComponent }
}
extension MetAttachment {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let p = o.s("path") else { return nil }
        self.init(path: p, met: o.s("met", ""), rows: o.i("rows", 0), matched: o.i("matched", 0), coverage: o.d("coverage", 0), added: o.strs("added"), skipped: o.strs("skipped"))
    }
}

struct TrajectoryJoin: Sendable, Equatable {
    var path, features: String; var rows, matched: Int; var coverage: Double; var added, replaced: [String]
    var fileName: String { (features as NSString).lastPathComponent }
}
extension TrajectoryJoin {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let p = o.s("path") else { return nil }
        self.init(path: p, features: o.s("features", ""), rows: o.i("rows", 0), matched: o.i("matched", 0), coverage: o.d("coverage", 0), added: o.strs("added"), replaced: o.strs("replaced"))
    }
}

struct ScoreRow: Identifiable, Sendable, Equatable { var id: String { name }; var name: String; var value: Double }

struct BenchmarkScores: Sendable, Equatable { var path: String; var rows: [ScoreRow] }
extension BenchmarkScores {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let p = o.s("path"), let data = o["data"]?.objectValue else { return nil }
        self.init(path: p, rows: data.compactMap { k, raw in raw.doubleValue.map { ScoreRow(name: k, value: $0) } }.sorted { $0.name < $1.name })
    }
}

struct WorldBenchBest: Identifiable, Sendable, Equatable, Codable {
    var id: String { group }; var group, family, method: String; var nrmsePct, eventRecoveryPct: Double?
}
extension WorldBenchBest {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let g = o.s("group") else { return nil }
        self.init(group: g, family: o.s("family", ""), method: o.s("method", ""), nrmsePct: o.d("nrmse_pct"), eventRecoveryPct: o.d("event_recovery_pct"))
    }
}

struct PoolRecord: Sendable, Equatable {
    var path: String; var rows: Int; var dropped = 0; var start, end: String?
    mutating func adopt(archive metadata: JSONValue) {
        guard let r = metadata["extra"]?["resample_rows"]?.intValue else { return }
        rows = r; dropped = metadata["extra"]?["resample_rows_dropped"]?.intValue ?? 0
    }
}

struct NormaliseRecord: Sendable, Equatable {
    var engine: String; var fit: FitSettings; var modelRun: String?; var samples: Int
    var variables: [String]; var pool: PoolRecord?; var oxO3, oxNO2, oxNO, oxUnit: String?
    var precursors: [String]?; var integration: String?; var strata: Int?; var anchors: Int?; var chronosMethod: String?
}

struct SeriesPayload: Sendable, Equatable, Codable {
    var path: String; var rows, shown: Int; var x: [String]; var columns: [String: [Double?]]
    var windowCount: Int { columns.keys.filter { $0.hasPrefix("window_") }.count }
    func points(_ column: String) -> [ChartPoint] {
        (columns[column] ?? []).enumerated().compactMap { i, v in v.map { ChartPoint(label: i < x.count ? x[i] : "", index: i, value: $0) } }
    }
}
extension SeriesPayload {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let p = o.s("path") else { return nil }
        let cols = (o["columns"]?.objectValue ?? [:]).compactMapValues { $0.arrayValue?.map(\.doubleValue) }
        self.init(path: p, rows: o.i("rows", 0), shown: o.i("shown", 0), x: o.arr("x").map { $0.stringValue ?? "" }, columns: cols)
    }
}

struct CalibrationPoint: Identifiable, Sendable, Equatable { var id: Double { x }; var x, y, low, high: Double; var n: Int; var bias, rmse: Double }
struct CalibrationPayload: Sendable, Equatable { var path: String; var rows: Int; var biasMax: Double; var points: [CalibrationPoint] }
extension CalibrationPayload {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let p = o.s("path") else { return nil }
        let pts = o.objs("points").compactMap { bin -> CalibrationPoint? in
            guard let x = bin.d("x"), let y = bin.d("y") else { return nil }
            return CalibrationPoint(x: x, y: y, low: bin.d("low", y), high: bin.d("high", y), n: bin.i("n", 0), bias: bin.d("bias", 0), rmse: bin.d("rmse", 0))
        }
        self.init(path: p, rows: o.i("rows", 0), biasMax: o.d("bias_max", 0), points: pts)
    }
}

struct SCMDonutPoint: Identifiable, Sendable, Equatable, Codable { var id: String { spec }; var spec: String; var radiusKm: Double; var att: Double?; var nDonors, nDropped: Int }
extension SCMDonutPoint {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let spec = o.s("spec") else { return nil }
        self.init(spec: spec, radiusKm: o.d("radius_km", 0), att: o.d("att"), nDonors: o.i("n_donors", 0), nDropped: o.i("n_dropped", 0))
    }
}

struct SCMHonestPoint: Identifiable, Sendable, Equatable, Codable { var id: Double { m }; var m, idLow, idHigh, ciLow, ciHigh: Double; var containsZeroID, containsZeroCI: Bool }
extension SCMHonestPoint {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let m = o.d("M") else { return nil }
        self.init(m: m, idLow: o.d("id_low", 0), idHigh: o.d("id_high", 0), ciLow: o.d("ci_low", 0), ciHigh: o.d("ci_high", 0),
                  containsZeroID: o.b("contains_zero_id", false), containsZeroCI: o.b("contains_zero_ci", false))
    }
}

struct StaggeredEventPoint: Identifiable, Sendable, Equatable, Codable { var id: Int { eventTime }; var eventTime: Int; var att: Double; var ciLow, ciHigh, pValue: Double?; var nUnits: Int }
extension StaggeredEventPoint {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let t = o.i("event_time"), let att = o.d("att") else { return nil }
        self.init(eventTime: t, att: att, ciLow: o.d("ci_low"), ciHigh: o.d("ci_high"), pValue: o.d("p_value"), nUnits: o.i("n_units", 0))
    }
}

struct ComponentPoint: Identifiable, Sendable, Equatable {
    var id: Int { index }; var index: Int; var value: Double; var time: String
    var readout: String {
        let when = time.isEmpty ? "#\(index)" : String(time.prefix(16)).replacingOccurrences(of: "T", with: " ")
        return "\(when)  ·  \(value.formatted(.number.precision(.significantDigits(1...4))))"
    }
}

struct ComponentSeries: Identifiable, Sendable, Equatable {
    var id: String { name }; var name, role: String; var sigma: Double; var level = false; var points: [ComponentPoint]
    func nearest(to x: Double) -> ComponentPoint? {
        guard x.isFinite, !points.isEmpty else { return nil }
        var lo = 0, hi = points.count - 1
        while lo < hi { let mid = (lo + hi) / 2; if Double(points[mid].index) < x { lo = mid + 1 } else { hi = mid } }
        return (lo > 0 && x - Double(points[lo - 1].index) < Double(points[lo].index) - x) ? points[lo - 1] : points[lo]
    }
    static func domain(_ series: [ComponentSeries]) -> ClosedRange<Double> {
        var values = series.flatMap { $0.points.map(\.value) }
        if !series.allSatisfy(\.level) { values.append(0) }
        guard let lo = values.min(), let hi = values.max() else { return -1...1 }
        let room = hi > lo ? (hi - lo) * 0.06 : max(abs(hi) * 0.06, 1)
        return (lo - room)...(hi + room)
    }
}
extension ComponentSeries {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let n = o.s("name") else { return nil }
        let times = o.arr("time")
        let pts = zip(o.arr("index"), o.arr("value")).enumerated().compactMap { pos, pair -> ComponentPoint? in
            guard let row = pair.0.intValue, let num = pair.1.doubleValue else { return nil }
            return ComponentPoint(index: row, value: num, time: times.indices.contains(pos) ? times[pos].stringValue ?? "" : "")
        }
        self.init(name: n, role: o.s("role", "component"), sigma: o.d("sigma", 0), level: o.b("level", false), points: pts)
    }
}

struct ComponentCycle: Identifiable, Sendable, Equatable {
    var id: String { name }; var name: String; var sigma: Double; var bins: [Int]; var mean, low, high: [Double]
    func nearestBin(to x: Double) -> Int? { bins.min { abs(Double($0) - x) < abs(Double($1) - x) } }
}
extension ComponentCycle {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let n = o.s("name") else { return nil }
        let bins = o.ints("bins"), mean = o.dbls("mean"), low = o.dbls("low"), high = o.dbls("high")
        guard !bins.isEmpty, mean.count == bins.count, low.count == bins.count, high.count == bins.count else { return nil }
        self.init(name: n, sigma: o.d("sigma", 0), bins: bins, mean: mean, low: low, high: high)
    }
}

struct ComponentPayload: Sendable, Equatable {
    static let defaultPanels = 5
    var path, kind: String; var rows: Int; var confounded: Bool; var components: [ComponentSeries]; var cycles: [ComponentCycle]
    var ranked: [ComponentSeries] {
        let scale = components.map(\.sigma).max() ?? 0
        return components.filter { $0.role == "contribution" || ($0.role == "remainder" && $0.sigma > scale * 1e-6) }.sorted { $0.sigma > $1.sigma }
    }
    var defaultSelection: Set<String> { Set(components.filter { $0.role == "contribution" }.prefix(Self.defaultPanels).map(\.name)) }
}
extension ComponentPayload {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let p = o.s("path") else { return nil }
        self.init(path: p, kind: o.s("kind", "none"), rows: o.i("rows", 0), confounded: o.b("confounded", false),
                  components: o.arr("components").compactMap(ComponentSeries.init), cycles: o.arr("cycles").compactMap(ComponentCycle.init))
    }
}

struct ChartPoint: Identifiable, Sendable, Equatable { var id: Int { index }; var label: String; var index: Int; var value: Double }

struct PolarCell: Sendable, Identifiable, Equatable {
    var id: String { "\(sector)#\(band)" }; var sector: Int; var direction: Double; var band: Int; var speed: Double; var mean: Double?; var count: Int
}
extension PolarCell {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let s = o.i("sector"), let b = o.i("speed_band") else { return nil }
        self.init(sector: s, direction: o.d("direction", 0), band: b, speed: o.d("speed", 0), mean: o.d("mean"), count: o.i("n", 0))
    }
}

struct PolarPayload: Sendable, Equatable {
    var cells: [PolarCell]; var sectors: Int; var speedEdges: [Double]; var wsCol, wdCol: String?; var derived: Bool
    var meanRange: ClosedRange<Double>? { let m = cells.compactMap(\.mean); return m.min().flatMap { lo in m.max().map { lo...$0 } } }
}
extension PolarPayload {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue else { return nil }
        self.init(cells: o.arr("cells").compactMap(PolarCell.init), sectors: o.i("sectors", 16), speedEdges: o.dbls("speed_edges"),
                  wsCol: o.s("ws_col"), wdCol: o.s("wd_col"), derived: o.b("derived", false))
    }
}

struct WindViewPayload: Sendable, Equatable {
    struct Rose: Sendable, Equatable { var sectors: Int; var edges: [Double]; var share: [[Double]] }
    var hasWind: Bool; var wsCol, wdCol: String?; var derived: Bool; var valueCol: String?; var speed, pollution: Rose?; var polar: PolarPayload?
    init(_ value: JSONValue) {
        let o = value.objectValue ?? [:]
        func rose(_ key: String) -> Rose? {
            guard let part = o[key]?.objectValue else { return nil }
            let share = part.arr("share").compactMap { $0.arrayValue?.compactMap(\.doubleValue) }
            return share.isEmpty ? nil : Rose(sectors: part.i("sectors", share.count), edges: part.dbls("edges"), share: share)
        }
        hasWind = o.b("has_wind", false); wsCol = o.s("ws_col"); wdCol = o.s("wd_col"); derived = o.b("derived", false)
        valueCol = o.s("value_col"); speed = rose("speed"); pollution = rose("pollution"); polar = o["polar"].flatMap(PolarPayload.init)
    }
}

struct TrendNumbers: Sendable, Equatable { var column: String; var slopePerYear, pValue: Double?; var autocorrelated: Bool; var low, high: Double?; var bootstrapped: Bool }
extension TrendNumbers {
    init?(_ value: JSONValue, column: String) {
        guard let o = value.objectValue else { return nil }
        self.init(column: column, slopePerYear: o.d("slope_per_year"), pValue: o.d("p_value"), autocorrelated: o.b("autocorrelated", false),
                  low: o.d("ci_low_per_year"), high: o.d("ci_high_per_year"), bootstrapped: o.s("ci_source") == "bootstrap")
    }
}

struct PDPCurve: Identifiable, Sendable, Equatable, Codable {
    var id: String { variable }; var variable: String; var x, mean, std: [Double]
    var xDomain: ClosedRange<Double> { let lo = x.min() ?? 0, hi = x.max() ?? 1; return lo < hi ? lo...hi : (lo - 1)...(hi + 1) }
    func nearestIndex(to value: Double) -> Int? { x.indices.min { abs(x[$0] - value) < abs(x[$1] - value) } }
    static func sharedDomain(_ curves: [PDPCurve]) -> ClosedRange<Double> {
        let lows = curves.flatMap { zip($0.mean, $0.std).map(-) }, highs = curves.flatMap { zip($0.mean, $0.std).map(+) }
        guard let lo = lows.min(), let hi = highs.max() else { return 0...1 }
        let pad = max((hi - lo) * 0.04, 1e-9); return (lo - pad)...(hi + pad)
    }
}
extension PDPCurve {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let v = o.s("variable"), let xs = o["x"]?.arrayValue, let ms = o["mean"]?.arrayValue else { return nil }
        let ss = o.arr("std")
        var x: [Double] = [], mean: [Double] = [], std: [Double] = []
        for (idx, pair) in zip(xs, ms).enumerated() {
            guard let at = pair.0.doubleValue, let resp = pair.1.doubleValue else { continue }
            x.append(at); mean.append(resp); std.append(ss.indices.contains(idx) ? ss[idx].doubleValue ?? 0 : 0)
        }
        guard !x.isEmpty else { return nil }
        self.init(variable: v, x: x, mean: mean, std: std)
    }
}

struct AttentionShare: Identifiable, Sendable, Equatable, Codable { var id: String { variable }; var variable, role: String; var attention, share, contextAttention: Double }
extension AttentionShare {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let v = o.s("variable"), let sh = o.d("share") else { return nil }
        self.init(variable: v, role: o.s("role", ""), attention: o.d("attention", 0), share: sh, contextAttention: o.d("context_attention", 0))
    }
}

struct EmbedPoint: Identifiable, Sendable, Equatable, Codable { var id: String { site }; var site: String; var x, y: Double; var group: String? }
extension EmbedPoint {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let s = o.s("site"), let x = o.d("x"), let y = o.d("y") else { return nil }
        self.init(site: s, x: x, y: y, group: o.s("group"))
    }
}

struct NetworkSite: Sendable, Identifiable, Equatable { var id: String { site }; var site: String; var regionalShare: Double; var regionalVariance, localVariance: Double? }
struct NetworkPayload: Sendable, Equatable { var sites: [NetworkSite]; var varianceRatio: Double? }
extension NetworkPayload {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue else { return nil }
        let sites = o.objs("sites").compactMap { r -> NetworkSite? in
            guard let s = r.s("site"), let sh = r.d("regional_share") else { return nil }
            return NetworkSite(site: s, regionalShare: sh, regionalVariance: r.d("regional_var"), localVariance: r.d("local_var"))
        }
        self.init(sites: sites, varianceRatio: o.d("variance_ratio"))
    }
}

struct ClusterRow: Sendable, Equatable, Identifiable {
    var id: Int { cluster }; var cluster, trajectories: Int; var freq: Double; var distanceKm, inflowDeg, heightM, targetMean, targetP90: Double?
}
struct ClusterSummaryPayload: Sendable, Equatable {
    var rows: [ClusterRow]
    var totalTrajectories: Int { rows.reduce(0) { $0 + $1.trajectories } }
    var hasTarget: Bool { rows.contains { $0.targetMean != nil } }
}
extension ClusterSummaryPayload {
    init?(_ value: JSONValue) {
        guard let cols = value["columns"]?.objectValue, let clusters = cols["cluster"]?.arrayValue, let counts = cols["n_trajectories"]?.arrayValue else { return nil }
        func num(_ k: String, _ i: Int) -> Double? { cols[k]?.arrayValue.flatMap { i < $0.count ? $0[i].doubleValue : nil } }
        let rows = clusters.enumerated().compactMap { i, raw -> ClusterRow? in
            guard i < counts.count, let cl = raw.intValue, let n = counts[i].intValue else { return nil }
            return ClusterRow(cluster: cl, trajectories: n, freq: num("freq", i) ?? 0, distanceKm: num("mean_dist_km", i),
                              inflowDeg: num("mean_inflow_deg", i), heightM: num("mean_height_m", i), targetMean: num("target_mean", i), targetP90: num("target_p90", i))
        }.sorted { $0.cluster < $1.cluster }
        self.init(rows: rows)
    }
}

struct ClusterPathPoint: Sendable, Equatable, Identifiable { var id: Int { index }; var index: Int; var lon, lat: Double }
struct ClusterPath: Sendable, Equatable, Identifiable { var id: Int { cluster }; var cluster: Int; var points: [ClusterPathPoint] }
struct ClusterCentroidPayload: Sendable, Equatable { var paths: [ClusterPath] }
extension ClusterCentroidPayload {
    init?(_ value: JSONValue) {
        guard let cols = value["columns"]?.objectValue, let clusters = cols["cluster"]?.arrayValue,
              let lons = cols["lon"]?.arrayValue, let lats = cols["lat"]?.arrayValue else { return nil }
        var grouped: [Int: [ClusterPathPoint]] = [:]
        for (i, raw) in clusters.enumerated() where i < lons.count && i < lats.count {
            if let cl = raw.intValue, let lon = lons[i].doubleValue, let lat = lats[i].doubleValue {
                grouped[cl, default: []].append(ClusterPathPoint(index: i, lon: lon, lat: lat))
            }
        }
        self.init(paths: grouped.keys.sorted().map { ClusterPath(cluster: $0, points: (grouped[$0] ?? []).sorted { $0.index < $1.index }) })
    }
}

struct ScreenSummary: Sendable, Equatable {
    var rows, clean: Int; var counts: [String: Int]
    func count(_ flag: String) -> Int { counts[flag] ?? 0 }
}
extension ScreenSummary {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue else { return nil }
        self.init(rows: o.i("n_rows", 0), clean: o.i("n_clean", 0), counts: (o["counts"]?.objectValue ?? [:]).compactMapValues(\.intValue))
    }
}

struct LagPoint: Sendable, Equatable, Identifiable {
    var id: Double { lag }; var lag, value: Double
    static func decode(_ value: JSONValue?) -> [LagPoint] {
        guard let cols = value?["columns"]?.objectValue, let lags = cols["lag"]?.arrayValue, let vals = cols["value"]?.arrayValue else { return [] }
        return zip(lags, vals).compactMap { l, v in l.doubleValue.flatMap { lv in v.doubleValue.map { LagPoint(lag: lv, value: $0) } } }
    }
}

struct LagSummary: Sendable, Equatable {
    var target: String; var driver: String?; var n: Int; var band: Double; var targetARLags, driverLags: [Int]; var peakLag: Int?; var prewhitened: Bool
}
extension LagSummary {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let t = o.s("target") else { return nil }
        self.init(target: t, driver: o.s("driver"), n: o.i("n", 0), band: o.d("band", 0),
                  targetARLags: o.ints("target_ar_lags"), driverLags: o.ints("driver_lags"), peakLag: o.i("peak_lag"), prewhitened: o.b("prewhitened", false))
    }
}

struct AssistantModel: Sendable, Equatable, Identifiable, Hashable {
    var id: String { name }; var name, label: String; var detail: String? = nil; var alive: Bool? = nil; var efforts: [String] = []
}
extension AssistantModel {
    init(name: String, label: String? = nil, detail: String? = nil, alive: Bool? = nil, efforts: [String] = []) {
        self.init(name: name, label: label ?? name, detail: detail, alive: alive, efforts: efforts)
    }
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let n = o.s("name") else { return nil }
        self.init(name: n, label: o.s("label", n), detail: o.s("detail"), alive: o.b("alive"), efforts: o.strs("efforts"))
    }
}

struct AssistantProvider: Identifiable, Sendable, Equatable, Hashable {
    var id, label, kind: String; var models: [AssistantModel]; var keySet: Bool; var installed = true
    var needsKey, hasKey, custom, hpc: Bool?; var keyEnv, address, savedAddress, defaultModel, baseURL: String?
    var isCLI: Bool { kind == "cli" }; var isServer: Bool { kind != "cli" }
    var isForwarded: Bool { kind == "hpc" || hpc == true }
    var hasStoredKey: Bool { hasKey == true || keySet == true }
    var keyNeeded: Bool { needsKey ?? (kind != "local" && keyEnv?.isEmpty == false) }
    var defaultModelName: String { (defaultModel?.isEmpty == false ? defaultModel : nil) ?? models.first?.name ?? "" }
}
extension AssistantProvider {
    init?(_ value: JSONValue) {
        guard let o = value.objectValue, let id = o.s("id") else { return nil }
        self.init(id: id, label: o.s("label", id), kind: o.s("kind", "api"), models: o.arr("models").compactMap(AssistantModel.init),
                  keySet: o.b("key_set", false), needsKey: o.b("needs_key"), hasKey: o.b("has_key"), custom: o.b("custom"), hpc: o.b("hpc"),
                  keyEnv: o.s("key_env"), address: o.s("address"), savedAddress: o.s("saved_address"), defaultModel: o.s("default_model"), baseURL: o.s("base_url"))
    }
}

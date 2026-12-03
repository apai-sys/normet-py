import Darwin
import Foundation

/// Where the Python engine lives.
///
/// Two layouts, alike below the root (`src/`, `native-mac/bridge/`):
///
/// * **bundled** — `Normet.app/Contents/Resources/engine`, written by
///   `native-mac/tools/build_app.sh`: its own Python in `python/`, marked by
///   `engine-manifest.json`.
/// * **checkout** — a normet repository with a Python environment, for development.
///
/// Resolution order (`startup(saved:)`): the bundled engine if the app carries one;
/// else the checkout remembered from last time; else `NORMET_REPO`; else the
/// checkout the binary was built in.
struct EngineConfig: Sendable, Equatable {
    var repoRoot: String

    static let manifestName = "engine-manifest.json"

    var isBundled: Bool {
        FileManager.default.fileExists(atPath: repoRoot + "/" + Self.manifestName)
    }

    /// The interpreter the bridge and every job run under. A bundled engine ships
    /// its own; a checkout takes the environment named by `NORMET_PYTHON`, else the
    /// conda env this project is developed in.
    var pythonPath: String {
        if isBundled { return repoRoot + "/python/bin/python3" }
        if let named = ProcessInfo.processInfo.environment["NORMET_PYTHON"], !named.isEmpty {
            return named
        }
        let conda = NSHomeDirectory() + "/miniforge3/envs/normet/bin/python"
        if FileManager.default.isExecutableFile(atPath: conda) { return conda }
        // `env` is not a Python: the bridge would be its argument and it would
        // try to execute the script. The system interpreter is the fallback; it
        // holds normet only when the package was pip-installed for it.
        return "/usr/bin/python3"
    }

    var bridgeScript: String { repoRoot + "/native-mac/bridge/normet_bridge.py" }
    var srcPath: String { repoRoot + "/src" }

    /// The engine inside this app, if it was built with one.
    static var bundled: EngineConfig? {
        guard let resources = Bundle.main.resourceURL else { return nil }
        let config = EngineConfig(
            repoRoot: resources.appendingPathComponent("engine", isDirectory: true).path)
        return config.isBundled ? config : nil
    }

    /// A copy of the checkout on the home volume, written by `tools/build_app.sh`.
    ///
    /// Python lists every folder on `sys.path` on each import. On the exFAT volume
    /// this repository lives on, a directory listing blocks for tens of seconds in
    /// a launchd context (`ls`, `find`, `ditto` and Python alike — measured
    /// 2026-12-02), while reading files works, so the bridge runs from this copy
    /// and the checkout is only read.
    static var stagedRoot: String { NSHomeDirectory() + "/.normet/engine" }

    var isStaged: Bool {
        FileManager.default.fileExists(atPath: repoRoot + "/engine-source.json")
    }

    /// The checkout a staged copy was made from, recorded at build time.
    static func sourceCheckout(of root: String) -> String? {
        guard let data = FileManager.default.contents(atPath: root + "/engine-source.json"),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return object["source"] as? String
    }

    static var staged: EngineConfig? {
        let config = EngineConfig(repoRoot: stagedRoot)
        return config.isStaged && config.isValid ? config : nil
    }

    /// The interpreter's own package directory. A staged bridge runs with `-S`
    /// (no site processing: the editable install's `.pth` names the checkout, and
    /// the first import scan would list the exFAT volume again), so third-party
    /// packages come in on `PYTHONPATH` instead.
    static func purelibs(of python: String) -> String {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = [
            "-S", "-c",
            "import sysconfig; p = sysconfig.get_paths(); print(p['purelib']); print(p['platlib'])",
        ]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = FileHandle.nullDevice
        guard (try? proc.run()) != nil else { return "" }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        let lines = String(decoding: data, as: UTF8.self)
            .split(separator: "\n").map(String.init).filter { !$0.isEmpty }
        var seen = Set<String>()
        return lines.filter { seen.insert($0).inserted }.joined(separator: ":")
    }

    /// The checkout a development binary sits in: `swift build` writes it under
    /// `native-mac/NormetNative/.build`, so the first folder above the executable
    /// holding the bridge is the checkout.
    static var checkoutAroundExecutable: String? {
        guard var dir = Bundle.main.executableURL?.resolvingSymlinksInPath()
            .deletingLastPathComponent() else { return nil }
        let fm = FileManager.default
        while dir.path != "/" && !dir.path.isEmpty {
            if fm.fileExists(atPath: dir.appendingPathComponent("native-mac/bridge/normet_bridge.py").path) {
                return dir.path
            }
            dir.deleteLastPathComponent()
        }
        return nil
    }

    static func startup(saved: String?) -> EngineConfig {
        if let bundled { return bundled }
        if let saved, !saved.isEmpty {
            let remembered = EngineConfig(repoRoot: saved)
            if !remembered.isBundled, remembered.isValid { return remembered }
        }
        if let named = ProcessInfo.processInfo.environment["NORMET_REPO"], !named.isEmpty,
            EngineConfig(repoRoot: named).isValid
        {
            return EngineConfig(repoRoot: named)
        }
        let checkout = checkoutAroundExecutable.map { EngineConfig(repoRoot: $0) }
        // A checkout on an external volume is only read: Python's import
        // machinery lists `sys.path` folders and that listing blocks there in a
        // launchd context, so the bridge runs from the staged copy instead.
        // `saved` and `NORMET_REPO` above are explicit choices and still win.
        if let checkout, checkout.isValid, !checkout.repoRoot.hasPrefix("/Volumes/") {
            return checkout
        }
        if let staged { return staged }
        return checkout
            ?? EngineConfig(repoRoot: FileManager.default.currentDirectoryPath)
    }

    var isValid: Bool {
        FileManager.default.isExecutableFile(atPath: pythonPath)
            && FileManager.default.fileExists(atPath: bridgeScript)
    }

    /// The environment the bridge, and through it every job, runs in.
    func environment(from base: [String: String] = ProcessInfo.processInfo.environment)
        -> [String: String]
    {
        var env = base
        env["PYTHONPATH"] = srcPath
        env["NORMET_BRIDGE_TRACE"] = NSHomeDirectory() + "/.normet/bridge-trace.log"
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        if isBundled {
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        }
        return env
    }

    /// The bridge's command line and environment.
    ///
    /// A checkout bridge runs with `-S`: site would process the editable
    /// install's `.pth`, which names this repository, and the first missing-module
    /// scan would list it (on the exFAT volume that blocks — see `stagedRoot`).
    /// The repository's `src/` and the interpreter's package directory go on
    /// `PYTHONPATH` instead, and the bridge's jobs add `-S` the same way. A
    /// bundled engine carries its own interpreter, whose site is its own.
    func launch() -> (arguments: [String], environment: [String: String]) {
        var env = environment()
        guard !isBundled else { return (["-u", bridgeScript], env) }
        let libs = Self.purelibs(of: pythonPath)
        env["PYTHONPATH"] = [srcPath, libs].filter { !$0.isEmpty }.joined(separator: ":")
        return (["-S", "-u", bridgeScript], env)
    }
}

/// One decoded reply, keyed by the request that asked for it.
enum BridgeError: LocalizedError {
    case notStarted
    case exited(String)
    case failed(String)
    case timedOut

    var errorDescription: String? {
        switch self {
        case .notStarted: "The engine bridge is not running."
        case let .exited(text): "The engine bridge stopped: \(text)"
        case let .failed(text): text
        case .timedOut: "The engine did not answer in time."
        }
    }
}

/// The app's connection to the bridge: one process, one JSON object per line.
///
/// Requests carry an id and are answered with the same id, so replies can be
/// routed to continuations rather than assumed to arrive in order. The actor owns
/// the pipes; nothing outside it touches them.
actor BridgeClient {
    private let config: EngineConfig
    private var process: Process?
    private var inbox: Pipe?
    private var outbox: Pipe?
    private var reading: FileHandle?
    private var stdin: FileHandle?
    private var buffer = Data()
    private var nextID = 1
    // One request on the wire at a time: the reply is read by the caller, so two
    // callers interleaved would each read the other's answer. The panel and the
    // launch task both ask at start-up, which is exactly that case.
    private var inFlight = false
    private var gate: [CheckedContinuation<Void, Never>] = []
    private var waiting: [Int: CheckedContinuation<JSONValue, Error>] = [:]


    init(config: EngineConfig) {
        self.config = config
    }

    var isRunning: Bool { process?.isRunning ?? false }

    func start() throws {
        guard process == nil else { return }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: config.pythonPath)
        let launch = config.launch()
        proc.arguments = launch.arguments
        proc.environment = launch.environment
        if config.isStaged {
            proc.currentDirectoryURL = URL(fileURLWithPath: config.repoRoot)
        }
        let input = Pipe()
        let output = Pipe()
        inbox = input
        outbox = output
        proc.standardInput = input
        proc.standardOutput = output
        let errPath = NSHomeDirectory() + "/.normet/bridge.err"
        FileManager.default.createFile(atPath: errPath, contents: nil)
        proc.standardError = (try? FileHandle(forWritingTo: URL(fileURLWithPath: errPath)))
            ?? FileHandle.nullDevice
        try proc.run()
        process = proc
        stdin = input.fileHandleForWriting
        reading = output.fileHandleForReading
    }

    func stop() {
        try? stdin?.close()
        stdin = nil
        process?.terminate()
        process = nil
        reading = nil
        inbox = nil
        outbox = nil
        failWaiting("the engine was stopped")
    }

    private func failWaiting(_ reason: String) {
        for (_, continuation) in waiting {
            continuation.resume(throwing: BridgeError.exited(reason))
        }
        waiting.removeAll()
    }

    /// One request, one reply, read off the pipe in order.
    ///
    /// The reply is read here, in the caller, rather than by a background reader
    /// that routes it by id: the app sends one request at a time (a job poll is
    /// one too), and a synchronous read needs no thread to be scheduled -- which
    /// under `open` was the whole of the trouble.
    func call(_ method: String, _ params: [String: JSONValue] = [:],
              onEvent: (@Sendable (JSONValue) async -> Void)? = nil) async throws -> JSONValue {
        guard let stdin, let reading else { throw BridgeError.notStarted }
        await enter()
        // Released however the call ends: an encode or a write that throws used to
        // leave the gate shut, and every later request waited on a bridge that was
        // answering.
        defer { leave() }
        let id = nextID
        nextID += 1
        let payload: JSONValue = .object([
            "id": .int(id), "method": .string(method), "params": .object(params),
        ])
        var line = try JSONEncoder().encode(payload)
        line.append(0x0A)
        try stdin.write(contentsOf: line)
        while true {
            if let newline = buffer.firstIndex(of: 0x0A) {
                let chunk = buffer[buffer.startIndex..<newline]
                buffer.removeSubrange(buffer.startIndex...newline)
                let value = try JSONDecoder().decode(JSONValue.self, from: Data(chunk))
                // A line that carries an event is progress on the running request,
                // not its answer: the request is still in flight.
                if value["event"] != nil {
                    await onEvent?(value["event"] ?? .null)
                    continue
                }
                if value["id"]?.intValue != id { continue }  // the stop's own reply
                if value["ok"]?.boolValue == true {
                    return value["result"] ?? .null
                }
                throw BridgeError.failed(value["error"]?.stringValue ?? "unknown error")
            }
            let more = reading.availableData
            if more.isEmpty { throw BridgeError.exited("the engine stopped") }
            buffer.append(more)
        }
    }

    /// Writes a request and does not wait for its reply.
    ///
    /// For `ask_stop`: the streaming answer holds the gate, so a stop that queued
    /// behind it would arrive after the answer ended. Its reply is skipped by the
    /// reading loop (an id with no waiter is ignored).
    func writeOnly(_ method: String, _ params: [String: JSONValue] = [:]) throws {
        guard let stdin else { throw BridgeError.notStarted }
        let id = nextID
        nextID += 1
        let payload: JSONValue = .object([
            "id": .int(id), "method": .string(method), "params": .object(params),
        ])
        var line = try JSONEncoder().encode(payload)
        line.append(0x0A)
        try stdin.write(contentsOf: line)
    }

    private func enter() async {
        if !inFlight {
            inFlight = true
            return
        }
        await withCheckedContinuation { gate.append($0) }
    }

    private func leave() {
        if gate.isEmpty {
            inFlight = false
        } else {
            gate.removeFirst().resume()
        }
    }
}

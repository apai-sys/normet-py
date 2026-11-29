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
        if let saved, !saved.isEmpty, FileManager.default.fileExists(atPath: saved) {
            let remembered = EngineConfig(repoRoot: saved)
            if !remembered.isBundled, remembered.isValid { return remembered }
        }
        if let env = ProcessInfo.processInfo.environment["NORMET_REPO"], !env.isEmpty {
            return EngineConfig(repoRoot: env)
        }
        return EngineConfig(
            repoRoot: checkoutAroundExecutable ?? FileManager.default.currentDirectoryPath)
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
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        if isBundled {
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        }
        return env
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
    private var stdin: FileHandle?
    private var buffer = Data()
    private var nextID = 1
    private var waiting: [Int: CheckedContinuation<JSONValue, Error>] = [:]
    private var readTask: Task<Void, Never>?

    init(config: EngineConfig) {
        self.config = config
    }

    var isRunning: Bool { process?.isRunning ?? false }

    func start() throws {
        guard process == nil else { return }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: config.pythonPath)
        proc.arguments = ["-u", config.bridgeScript]
        proc.environment = config.environment()
        let input = Pipe()
        let output = Pipe()
        proc.standardInput = input
        proc.standardOutput = output
        proc.standardError = FileHandle.nullDevice
        try proc.run()
        process = proc
        stdin = input.fileHandleForWriting
        let handle = output.fileHandleForReading
        readTask = Task.detached { [weak self] in
            await self?.readLoop(handle)
        }
    }

    func stop() {
        readTask?.cancel()
        readTask = nil
        try? stdin?.close()
        stdin = nil
        process?.terminate()
        process = nil
        for (_, continuation) in waiting {
            continuation.resume(throwing: BridgeError.exited("the engine was stopped"))
        }
        waiting.removeAll()
    }

    private func readLoop(_ handle: FileHandle) async {
        do {
            for try await line in handle.bytes.lines {
                guard let data = line.data(using: .utf8) else { continue }
                guard let value = try? JSONDecoder().decode(JSONValue.self, from: data)
                else { continue }
                let id = value["id"]?.intValue ?? -1
                guard let continuation = waiting.removeValue(forKey: id) else { continue }
                if value["ok"]?.boolValue == true {
                    continuation.resume(returning: value["result"] ?? .null)
                } else {
                    continuation.resume(
                        throwing: BridgeError.failed(
                            value["error"]?.stringValue ?? "unknown error"))
                }
            }
        } catch {
            // The pipe closed; the waiters are told below.
        }
        let text = "bridge exited"
        for (_, continuation) in waiting {
            continuation.resume(throwing: BridgeError.exited(text))
        }
        waiting.removeAll()
    }

    /// One request, one reply.
    func call(_ method: String, _ params: [String: JSONValue] = [:]) async throws -> JSONValue {
        guard let stdin else { throw BridgeError.notStarted }
        let id = nextID
        nextID += 1
        let payload: JSONValue = .object([
            "id": .int(id), "method": .string(method), "params": .object(params),
        ])
        let data = try JSONEncoder().encode(payload)
        var line = data
        line.append(0x0A)
        try stdin.write(contentsOf: line)
        return try await withCheckedThrowingContinuation { continuation in
            waiting[id] = continuation
        }
    }
}

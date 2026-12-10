import Darwin
import Foundation

/// Resolves the bundled, staged, or checkout Python engine layout and environment.
struct EngineConfig: Sendable, Equatable {
    var repoRoot: String
    static let manifestName = "engine-manifest.json"
    static var stagedRoot: String { NSHomeDirectory() + "/.normet/engine" }

    var isBundled: Bool { FileManager.default.fileExists(atPath: repoRoot + "/" + Self.manifestName) }
    var isStaged: Bool { FileManager.default.fileExists(atPath: repoRoot + "/engine-source.json") }
    var bridgeScript: String { repoRoot + "/native-mac/bridge/normet_bridge.py" }
    var srcPath: String { repoRoot + "/src" }
    var isValid: Bool { FileManager.default.isExecutableFile(atPath: pythonPath) && FileManager.default.fileExists(atPath: bridgeScript) }

    var pythonPath: String {
        if isBundled { return repoRoot + "/python/bin/python3" }
        if let named = ProcessInfo.processInfo.environment["NORMET_PYTHON"], !named.isEmpty { return named }
        let conda = NSHomeDirectory() + "/miniforge3/envs/normet/bin/python"
        return FileManager.default.isExecutableFile(atPath: conda) ? conda : "/usr/bin/python3"
    }

    static var bundled: EngineConfig? {
        guard let res = Bundle.main.resourceURL else { return nil }
        let cfg = EngineConfig(repoRoot: res.appendingPathComponent("engine", isDirectory: true).path)
        return cfg.isBundled ? cfg : nil
    }

    static func sourceCheckout(of root: String) -> String? {
        guard let data = FileManager.default.contents(atPath: root + "/engine-source.json"),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return obj["source"] as? String
    }

    static var staged: EngineConfig? {
        let cfg = EngineConfig(repoRoot: stagedRoot)
        return cfg.isStaged && cfg.isValid ? cfg : nil
    }

    static func purelibs(of python: String) -> String {
        let proc = Process(); let pipe = Pipe()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = ["-S", "-c", "import sysconfig; p = sysconfig.get_paths(); print(p['purelib']); print(p['platlib'])"]
        proc.standardOutput = pipe; proc.standardError = FileHandle.nullDevice
        guard (try? proc.run()) != nil else { return "" }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        var seen = Set<String>()
        return String(decoding: data, as: UTF8.self).split(separator: "\n").map(String.init)
            .filter { !$0.isEmpty && seen.insert($0).inserted }.joined(separator: ":")
    }

    static var checkoutAroundExecutable: String? {
        guard var dir = Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent() else { return nil }
        let fm = FileManager.default
        while dir.path != "/" && !dir.path.isEmpty {
            if fm.fileExists(atPath: dir.appendingPathComponent("native-mac/bridge/normet_bridge.py").path) { return dir.path }
            dir.deleteLastPathComponent()
        }
        return nil
    }

    static func startup(saved: String?) -> EngineConfig {
        if let bundled { return bundled }
        if let saved, !saved.isEmpty {
            let rem = EngineConfig(repoRoot: saved)
            if !rem.isBundled, rem.isValid { return rem }
        }
        if let named = ProcessInfo.processInfo.environment["NORMET_REPO"], !named.isEmpty,
           EngineConfig(repoRoot: named).isValid { return EngineConfig(repoRoot: named) }
        let checkout = checkoutAroundExecutable.map { EngineConfig(repoRoot: $0) }
        if let checkout, checkout.isValid, !checkout.repoRoot.hasPrefix("/Volumes/") { return checkout }
        if let staged { return staged }
        return checkout ?? EngineConfig(repoRoot: FileManager.default.currentDirectoryPath)
    }

    func environment(from base: [String: String] = ProcessInfo.processInfo.environment) -> [String: String] {
        var env = base
        env["PYTHONPATH"] = srcPath
        env["NORMET_BRIDGE_TRACE"] = NSHomeDirectory() + "/.normet/bridge-trace.log"
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        if isBundled { env["PYTHONNOUSERSITE"] = "1"; env["PYTHONDONTWRITEBYTECODE"] = "1" }
        return env
    }

    func launch() -> (arguments: [String], environment: [String: String]) {
        var env = environment()
        guard !isBundled else { return (["-u", bridgeScript], env) }
        let libs = Self.purelibs(of: pythonPath)
        env["PYTHONPATH"] = [srcPath, libs].filter { !$0.isEmpty }.joined(separator: ":")
        return (["-S", "-u", bridgeScript], env)
    }
}

enum BridgeError: LocalizedError {
    case notStarted, exited(String), failed(String), timedOut

    var errorDescription: String? {
        switch self {
        case .notStarted: "The engine bridge is not running."
        case let .exited(text): "The engine bridge stopped: \(text)"
        case let .failed(text): text
        case .timedOut: "The engine did not answer in time."
        }
    }
}

struct Envelope: Decodable {
    let id: Int?
    let ok: Bool?
    let error: String?
    let result: JSONValue?
    let event: JSONValue?
    let sessionID: String?
    let stream: Int?

    enum CodingKeys: String, CodingKey {
        case id, ok, error, result, event, stream
        case sessionID = "session_id"
    }
}

private final class LineBuffer: @unchecked Sendable {
    private var buffer = Data()
    private let lock = NSLock()

    func take(_ data: Data) -> [String] {
        lock.lock(); defer { lock.unlock() }
        buffer.append(data)
        var lines: [String] = []
        while let nl = buffer.firstIndex(of: 0x0A) {
            let chunk = buffer[buffer.startIndex..<nl]
            buffer.removeSubrange(buffer.startIndex...nl)
            if let s = String(data: chunk, encoding: .utf8) { lines.append(s) }
        }
        return lines
    }
}

/// Line-delimited JSON-RPC client over a persistent Python bridge subprocess.
actor BridgeClient {
    private let config: EngineConfig
    private var process: Process?
    private var stdinHandle: FileHandle?
    private var nextID = 0
    private var pending: [Int: CheckedContinuation<JSONValue, Error>] = [:]
    private var pendingEvents: [Int: @Sendable (JSONValue) -> Void] = [:]
    private var timeoutTasks: [Int: Task<Void, Never>] = [:]
    private var started = false
    private var eventHandler: (@Sendable (String, String?) -> Void)?
    private var terminationHandler: (@Sendable () -> Void)?

    init(config: EngineConfig) { self.config = config }
    var isRunning: Bool { started && (process?.isRunning ?? false) }
    func onEvent(_ handler: (@Sendable (String, String?) -> Void)?) { eventHandler = handler }
    func onTermination(_ handler: (@Sendable () -> Void)?) { terminationHandler = handler }

    func start() throws {
        guard !started else { return }
        let fm = FileManager.default
        guard fm.isExecutableFile(atPath: config.pythonPath) else { throw BridgeError.failed("Not found: \(config.pythonPath)") }
        guard fm.fileExists(atPath: config.bridgeScript) else { throw BridgeError.failed("Not found: \(config.bridgeScript)") }
        let proc = Process(), launch = config.launch()
        proc.executableURL = URL(fileURLWithPath: config.pythonPath)
        proc.arguments = launch.arguments
        proc.environment = launch.environment
        if config.isStaged { proc.currentDirectoryURL = URL(fileURLWithPath: config.repoRoot) }
        let input = Pipe(), output = Pipe(), err = Pipe()
        proc.standardInput = input; proc.standardOutput = output
        let errPath = NSHomeDirectory() + "/.normet/bridge.err"
        fm.createFile(atPath: errPath, contents: nil)
        proc.standardError = (try? FileHandle(forWritingTo: URL(fileURLWithPath: errPath))) ?? FileHandle.nullDevice
        proc.terminationHandler = { [weak self] _ in Task { await self?.handleTermination() } }
        do { try proc.run() } catch { throw BridgeError.failed("Could not launch the engine: \(error.localizedDescription)") }
        process = proc; stdinHandle = input.fileHandleForWriting; started = true

        let outBuf = LineBuffer()
        output.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            for line in outBuf.take(data) { Task { await self?.receive(line: line) } }
        }
        let errBuf = LineBuffer()
        err.fileHandleForReading.readabilityHandler = { h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            for line in errBuf.take(data) { FileHandle.standardError.write(Data(("normet-bridge: " + line + "\n").utf8)) }
        }
    }

    private func handleTermination() {
        started = false; process = nil; stdinHandle = nil
        failWaiting("the engine stopped")
        terminationHandler?()
    }

    static func envelope(from line: String) -> Envelope? {
        try? JSONDecoder().decode(Envelope.self, from: Data(line.utf8))
    }

    private func receive(line: String) {
        guard let env = Self.envelope(from: line) else {
            FileHandle.standardError.write(Data("normet-bridge: unreadable response: \(line.prefix(200))\n".utf8))
            return
        }
        if let event = env.event {
            if let name = event.stringValue, event.objectValue == nil { eventHandler?(name, env.sessionID) }
            for handler in pendingEvents.values { handler(event) }
            return
        }
        guard let id = env.id, let cont = pending.removeValue(forKey: id) else { return }
        pendingEvents.removeValue(forKey: id)
        timeoutTasks.removeValue(forKey: id)?.cancel()
        if env.ok == true { cont.resume(returning: env.result ?? .null) }
        else { cont.resume(throwing: BridgeError.failed(env.error ?? "unknown engine error")) }
    }

    private func encodeLine(_ id: Int, _ method: String, _ params: [String: JSONValue]) throws -> Data {
        var line = try JSONEncoder().encode(JSONValue.object(["id": .int(id), "method": .string(method), "params": .object(params)]))
        line.append(0x0A)
        return line
    }

    func call(_ method: String, _ params: [String: JSONValue] = [:],
              timeout: TimeInterval = 300,
              onEvent: (@Sendable (JSONValue) -> Void)? = nil) async throws -> JSONValue {
        try start()
        guard let stdin = stdinHandle else { throw BridgeError.notStarted }
        nextID += 1; let id = nextID
        let line = try encodeLine(id, method, params)
        if timeout > 0, timeout < .infinity {
            timeoutTasks[id] = Task { [weak self] in
                try? await Task.sleep(nanoseconds: UInt64(timeout * 1_000_000_000))
                guard !Task.isCancelled else { return }
                await self?.timeOut(id: id)
            }
        }
        return try await withCheckedThrowingContinuation { cont in
            pending[id] = cont
            if let onEvent { pendingEvents[id] = onEvent }
            do { try stdin.write(contentsOf: line) } catch {
                pending.removeValue(forKey: id); pendingEvents.removeValue(forKey: id)
                timeoutTasks.removeValue(forKey: id)?.cancel()
                cont.resume(throwing: BridgeError.exited(error.localizedDescription))
            }
        }
    }

    func call<T: Decodable & Sendable>(
        _ method: String, _ params: [String: JSONValue] = [:], as type: T.Type,
        timeout: TimeInterval = 300
    ) async throws -> T {
        let value = try await call(method, params, timeout: timeout)
        do { return try value.decoded(type) } catch { throw BridgeError.failed("\(error)") }
    }

    private func timeOut(id: Int) {
        timeoutTasks.removeValue(forKey: id)
        guard let cont = pending.removeValue(forKey: id) else { return }
        pendingEvents.removeValue(forKey: id)
        cont.resume(throwing: BridgeError.timedOut)
    }

    func writeOnly(_ method: String, _ params: [String: JSONValue] = [:]) throws {
        try start()
        guard let stdin = stdinHandle else { throw BridgeError.notStarted }
        nextID += 1
        try stdin.write(contentsOf: try encodeLine(nextID, method, params))
    }

    func stop() {
        terminationHandler = nil
        stdinHandle?.closeFile(); stdinHandle = nil
        process?.terminate(); process = nil; started = false
        failWaiting("the engine was stopped")
    }

    private func failWaiting(_ reason: String) {
        let waiting = pending; pending.removeAll(); pendingEvents.removeAll()
        for (_, task) in timeoutTasks { task.cancel() }
        timeoutTasks.removeAll()
        for (_, cont) in waiting { cont.resume(throwing: BridgeError.exited(reason)) }
    }
}

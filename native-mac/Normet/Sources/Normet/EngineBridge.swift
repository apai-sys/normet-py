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
    /// `native-mac/Normet/.build`, so the first folder above the executable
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

/// One JSON-RPC envelope from the bridge.
///
/// `event` is an untyped value because the wire carries two shapes: a push line
/// names a string (`{"event": "assistant"}`), while a running request's progress
/// line carries an object (`{"event": {"type": "tool", ...}, "stream": n}`).
/// Typing it `String?` made the progress lines fail to decode, and `receive()`
/// dropped them, so an `ask_stream` caller's per-call event handler never fired.
struct Envelope: Decodable {
    let id: Int?
    let ok: Bool?
    let error: String?
    let result: JSONValue?
    /// A push line's name, or a running request's progress event object.
    let event: JSONValue?
    let sessionID: String?
    let stream: Int?

    enum CodingKeys: String, CodingKey {
        case id, ok, error, result, event, stream
        case sessionID = "session_id"
    }
}

/// Accumulates bytes from a pipe and splits off whole newline-delimited lines. Called
/// from a `readabilityHandler` on an arbitrary queue, so it guards its buffer.
private final class LineBuffer: @unchecked Sendable {
    private var buffer = Data()
    private let lock = NSLock()

    func take(_ data: Data) -> [String] {
        lock.lock(); defer { lock.unlock() }
        buffer.append(data)
        var lines: [String] = []
        while let nl = buffer.firstIndex(of: 0x0A) {
            let lineData = buffer[buffer.startIndex..<nl]
            buffer.removeSubrange(buffer.startIndex...nl)
            if let s = String(data: lineData, encoding: .utf8) { lines.append(s) }
        }
        return lines
    }
}

/// The app's connection to the bridge: one process, one JSON object per line.
///
/// Requests carry an id and are answered with the same id, so replies can be
/// routed to continuations rather than assumed to arrive in order. A background
/// reader drains stdout, so a line the bridge pushes without being asked —
/// `{"event": "assistant", "session_id": ...}` while a turn streams — reaches the
/// listener at once instead of waiting for the next request to read the pipe.
actor BridgeClient {
    private let config: EngineConfig
    private var process: Process?
    private var stdinHandle: FileHandle?
    private var nextID = 0
    private var pending: [Int: CheckedContinuation<JSONValue, Error>] = [:]
    private var pendingEvents: [Int: @Sendable (JSONValue) -> Void] = [:]
    private var timeoutTasks: [Int: Task<Void, Never>] = [:]
    private var started = false
    /// What the bridge pushes without being asked (`event`, optional `session_id`).
    private var eventHandler: (@Sendable (String, String?) -> Void)?
    private var terminationHandler: (@Sendable () -> Void)?

    init(config: EngineConfig) {
        self.config = config
    }

    var isRunning: Bool { started && (process?.isRunning ?? false) }

    /// Listen for the bridge's push lines (`"assistant"`). Set once per client; a
    /// later call replaces the listener.
    func onEvent(_ handler: (@Sendable (String, String?) -> Void)?) { eventHandler = handler }

    /// Listen for the daemon's death: the model then reads it as "the engine stopped
    /// under the window" and brings it back.
    func onTermination(_ handler: (@Sendable () -> Void)?) { terminationHandler = handler }

    func start() throws {
        guard !started else { return }
        let fm = FileManager.default
        guard fm.isExecutableFile(atPath: config.pythonPath) else {
            throw BridgeError.failed("Not found: \(config.pythonPath)")
        }
        guard fm.fileExists(atPath: config.bridgeScript) else {
            throw BridgeError.failed("Not found: \(config.bridgeScript)")
        }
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
        let err = Pipe()
        proc.standardInput = input
        proc.standardOutput = output
        proc.standardError = err
        let errPath = NSHomeDirectory() + "/.normet/bridge.err"
        fm.createFile(atPath: errPath, contents: nil)
        proc.standardError = (try? FileHandle(forWritingTo: URL(fileURLWithPath: errPath)))
            ?? FileHandle.nullDevice
        proc.terminationHandler = { [weak self] _ in
            guard let self else { return }
            Task { await self.handleTermination() }
        }
        do {
            try proc.run()
        } catch {
            throw BridgeError.failed("Could not launch the engine: \(error.localizedDescription)")
        }
        process = proc
        stdinHandle = input.fileHandleForWriting
        started = true

        let out = output.fileHandleForReading
        let outBuffer = LineBuffer()
        out.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil; return }
            for line in outBuffer.take(data) {
                Task { await self?.receive(line: line) }
            }
        }
        let errPipe = err.fileHandleForReading
        let errBuffer = LineBuffer()
        errPipe.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil; return }
            for line in errBuffer.take(data) {
                FileHandle.standardError.write(Data(("normet-bridge: " + line + "\n").utf8))
            }
        }
    }

    private func handleTermination() {
        started = false
        process = nil
        stdinHandle = nil
        let waiting = pending
        pending.removeAll()
        pendingEvents.removeAll()
        for (_, task) in timeoutTasks { task.cancel() }
        timeoutTasks.removeAll()
        for (_, cont) in waiting { cont.resume(throwing: BridgeError.exited("the engine stopped")) }
        terminationHandler?()
    }

    /// Decode one line, or nothing when it is not an envelope. Kept apart from
    /// `receive` so a test can feed a line without a running process.
    static func envelope(from line: String) -> Envelope? {
        try? JSONDecoder().decode(Envelope.self, from: Data(line.utf8))
    }

    private func receive(line: String) {
        guard let env = Self.envelope(from: line) else {
            FileHandle.standardError.write(
                Data("normet-bridge: unreadable response: \(line.prefix(200))\n".utf8))
            return
        }
        if let event = env.event {
            // A push answers nothing: a string name goes to the global listener; the
            // value whole -- a string or a running request's event object -- goes to
            // the caller streaming on this connection, if any.
            if let name = event.stringValue, event.objectValue == nil {
                eventHandler?(name, env.sessionID)
            }
            let handlers = pendingEvents.values
            for handler in handlers { handler(event) }
            return
        }
        guard let id = env.id, let cont = pending.removeValue(forKey: id) else { return }
        pendingEvents.removeValue(forKey: id)
        timeoutTasks.removeValue(forKey: id)?.cancel()
        if env.ok == true {
            cont.resume(returning: env.result ?? .null)
        } else {
            cont.resume(throwing: BridgeError.failed(env.error ?? "unknown engine error"))
        }
    }

    /// Send a request and await its result.
    func call(_ method: String, _ params: [String: JSONValue] = [:],
              timeout: TimeInterval = 300,
              onEvent: (@Sendable (JSONValue) -> Void)? = nil) async throws -> JSONValue {
        try start()
        guard let stdin = stdinHandle else { throw BridgeError.notStarted }
        nextID += 1
        let id = nextID
        let request: JSONValue = .object([
            "id": .int(id), "method": .string(method), "params": .object(params),
        ])
        let data = try JSONEncoder().encode(request)
        var line = data
        line.append(0x0A)
        armTimeout(id: id, method: method, after: timeout)
        return try await withCheckedThrowingContinuation { cont in
            pending[id] = cont
            if let onEvent { pendingEvents[id] = onEvent }
            do {
                try stdin.write(contentsOf: line)
            } catch {
                pending.removeValue(forKey: id)
                pendingEvents.removeValue(forKey: id)
                timeoutTasks.removeValue(forKey: id)?.cancel()
                cont.resume(throwing: BridgeError.exited(error.localizedDescription))
            }
        }
    }

    /// Send a request and decode its result into a typed model.
    func call<T: Decodable & Sendable>(
        _ method: String, _ params: [String: JSONValue] = [:], as type: T.Type,
        timeout: TimeInterval = 300
    ) async throws -> T {
        let value = try await call(method, params, timeout: timeout)
        do {
            return try value.decoded(type)
        } catch {
            throw BridgeError.failed("\(error)")
        }
    }

    /// Watch one request's deadline: the actor removes and fails it if it is still
    /// waiting. Stored and cancelled as soon as the reply arrives so polling never
    /// leaks sleeping tasks.
    private func armTimeout(id: Int, method: String, after: TimeInterval) {
        guard after > 0, after < .infinity else { return }
        timeoutTasks[id] = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(after * 1_000_000_000))
            guard !Task.isCancelled else { return }
            await self?.timeOut(id: id)
        }
    }

    private func timeOut(id: Int) {
        timeoutTasks.removeValue(forKey: id)
        guard let cont = pending.removeValue(forKey: id) else { return }
        pendingEvents.removeValue(forKey: id)
        cont.resume(throwing: BridgeError.timedOut)
    }

    /// Writes a request and does not wait for its reply.
    ///
    /// For `ask_stop`: the streaming answer holds the connection, so a stop that
    /// queued behind it would arrive after the answer ended. Its reply has no
    /// waiter and is ignored.
    func writeOnly(_ method: String, _ params: [String: JSONValue] = [:]) throws {
        try start()
        guard let stdin = stdinHandle else { throw BridgeError.notStarted }
        nextID += 1
        let payload: JSONValue = .object([
            "id": .int(nextID), "method": .string(method), "params": .object(params),
        ])
        var line = try JSONEncoder().encode(payload)
        line.append(0x0A)
        try stdin.write(contentsOf: line)
    }

    func stop() {
        terminationHandler = nil
        stdinHandle?.closeFile()
        stdinHandle = nil
        process?.terminate()
        process = nil
        started = false
        failWaiting("the engine was stopped")
    }

    private func failWaiting(_ reason: String) {
        for (_, continuation) in pending {
            continuation.resume(throwing: BridgeError.exited(reason))
        }
        pending.removeAll()
        pendingEvents.removeAll()
        for (_, task) in timeoutTasks { task.cancel() }
        timeoutTasks.removeAll()
    }
}

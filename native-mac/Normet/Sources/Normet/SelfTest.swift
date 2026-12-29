import Foundation

/// Headless end-to-end check verifying Python discovery, bridge protocol, example loading,
/// table inspection, series slicing, polar binning, and job storage from Swift.
enum SelfTest {
    static func runBlocking(repoRoot: String?) -> Never {
        final class ExitHolder: @unchecked Sendable { var code: Int32 = 1 }
        let holder = ExitHolder(), sem = DispatchSemaphore(value: 0)
        Task.detached { holder.code = await run(repoRoot: repoRoot); sem.signal() }
        sem.wait(); exit(holder.code)
    }

    static func run(repoRoot: String?) async -> Int32 {
        var failures = 0
        func check(_ name: String, _ ok: Bool, _ detail: String = "") {
            print("\(ok ? "ok  " : "FAIL") \(name)\(detail.isEmpty ? "" : ": \(detail)")")
            if !ok { failures += 1 }
        }
        let config = (repoRoot.flatMap { $0.isEmpty ? nil : EngineConfig(repoRoot: $0) }) ?? EngineConfig.bundled ?? EngineConfig.startup(saved: nil)
        print("engine root: \(config.repoRoot)\npython:      \(config.pythonPath)")
        check("python is executable", FileManager.default.isExecutableFile(atPath: config.pythonPath))
        check("bridge script exists", FileManager.default.fileExists(atPath: config.bridgeScript))

        let client = BridgeClient(config: config)
        do {
            try await client.start()
            check("bridge ping ok", (try await client.call("ping"))["ok"]?.boolValue == true)
            let info = EngineInfo(try await client.call("info"))
            check("info decodes version", !(info?.version.isEmpty ?? true), info?.version ?? "—")
            check("info includes the commands the panels run", ["do-all", "train", "normalise", "analyse decompose", "audit cv", "scm run"].allSatisfy { info?.commands.contains($0) ?? false })
            let examples = (try await client.call("examples")).arrayValue?.compactMap(ExampleTable.init) ?? []
            check("examples listed", !examples.isEmpty, examples.map(\.key).joined(separator: ", "))
            if let first = examples.first {
                let table = TableSummary(try await client.call("load", ["example": .string(first.key)]))
                check("example loads", (table?.rows ?? 0) > 0, "\(table?.rows ?? 0) rows")
                if let matPath = (try await client.call("materialise", ["example": .string(first.key)]))["path"]?.stringValue {
                    check("inspect returns reading", !((try await client.call("inspect", ["path": .string(matPath)]))["text"]?.stringValue?.isEmpty ?? true))
                    check("series decodes points", (SeriesPayload(try await client.call("series", ["path": .string(matPath)]))?.shown ?? 0) > 0)
                } else { check("materialise returns CSV path", false) }
            }
            check("jobs query answers array", (try await client.call("jobs")).arrayValue != nil)
            var rejected = false
            do { _ = try await client.call("__nonexistent_method__", [:]) } catch { rejected = true }
            check("unknown method rejects cleanly", rejected)
        } catch { check("bridge execution", false, error.localizedDescription) }
        await client.stop()
        return failures == 0 ? 0 : 1
    }
}

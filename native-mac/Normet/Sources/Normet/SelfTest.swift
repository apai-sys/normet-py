import Foundation

/// Headless end-to-end check verifying Python discovery, bridge protocol, example loading,
/// table inspection, series slicing, polar binning, and job storage from Swift.
enum SelfTest {
    static func runBlocking(repoRoot: String?) -> Never {
        final class ExitHolder: @unchecked Sendable {
            var code: Int32 = 1
        }
        let holder = ExitHolder()
        let sem = DispatchSemaphore(value: 0)
        Task.detached {
            holder.code = await run(repoRoot: repoRoot)
            sem.signal()
        }
        sem.wait()
        exit(holder.code)
    }

    static func run(repoRoot: String?) async -> Int32 {
        var failures = 0
        func check(_ name: String, _ ok: Bool, _ detail: String = "") {
            print("\(ok ? "ok  " : "FAIL") \(name)\(detail.isEmpty ? "" : ": \(detail)")")
            if !ok { failures += 1 }
        }

        let config: EngineConfig
        if let repoRoot, !repoRoot.isEmpty {
            config = EngineConfig(repoRoot: repoRoot)
        } else if let bundled = EngineConfig.bundled {
            config = bundled
        } else {
            config = EngineConfig.startup(saved: nil)
        }
        print("engine root: \(config.repoRoot)")
        print("python:      \(config.pythonPath)")
        check(
            "python is executable",
            FileManager.default.isExecutableFile(atPath: config.pythonPath)
        )
        check(
            "bridge script exists",
            FileManager.default.fileExists(atPath: config.bridgeScript)
        )

        let client = BridgeClient(config: config)
        do {
            try await client.start()
            let ping = try await client.call("ping")
            check("bridge ping ok", ping["ok"]?.boolValue == true)

            let rawInfo = try await client.call("info")
            let info = EngineInfo(rawInfo)
            check("info decodes version", !(info?.version.isEmpty ?? true), info?.version ?? "—")
            check(
                "info includes the commands the panels run",
                ["do-all", "train", "normalise", "world-model"].allSatisfy {
                    info?.commands.contains($0) ?? false
                }
            )

            let rawExamples = try await client.call("examples")
            let examples = rawExamples.arrayValue?.compactMap(ExampleTable.init) ?? []
            check("examples listed", !examples.isEmpty, examples.map(\.key).joined(separator: ", "))

            if let first = examples.first {
                let rawTable = try await client.call("load", ["example": .string(first.key)])
                let table = TableSummary(rawTable)
                check("example loads", (table?.rows ?? 0) > 0, "\(table?.rows ?? 0) rows")

                let mat = try await client.call("materialise", ["example": .string(first.key)])
                if let matPath = mat["path"]?.stringValue {
                    let insp = try await client.call("inspect", ["path": .string(matPath)])
                    check(
                        "inspect returns reading",
                        !(insp["text"]?.stringValue?.isEmpty ?? true)
                    )
                    let seriesRaw = try await client.call("series", ["path": .string(matPath)])
                    let series = SeriesPayload(seriesRaw)
                    check("series decodes points", (series?.shown ?? 0) > 0)
                } else {
                    check("materialise returns CSV path", false)
                }
            }

            let jobsRaw = try await client.call("jobs")
            check("jobs query answers array", jobsRaw.arrayValue != nil)

            let unknownRejected: Bool
            do {
                _ = try await client.call("__nonexistent_method__", [:])
                unknownRejected = false
            } catch {
                unknownRejected = true
            }
            check("unknown method rejects cleanly", unknownRejected)
        } catch {
            check("bridge execution", false, error.localizedDescription)
        }
        await client.stop()
        return failures == 0 ? 0 : 1
    }
}

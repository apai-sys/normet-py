import Darwin
import Foundation
import Testing

@testable import NormetNative

/// The app keeps one engine process, however often it is asked to connect.
@MainActor
@Suite("engine lifecycle", .serialized)
struct EngineLifecycleTests {
    /// A checkout whose bridge answers anything and notes each process it runs as.
    private struct FakeCheckout {
        let root: URL

        init() throws {
            root = FileManager.default.temporaryDirectory
                .appendingPathComponent("normet-engine-\(UUID().uuidString)", isDirectory: true)
            let bridge = root.appendingPathComponent("native-mac/bridge", isDirectory: true)
            try FileManager.default.createDirectory(at: bridge, withIntermediateDirectories: true)
            let script = """
                import json, os, sys
                with open(os.path.join(os.path.dirname(__file__), "pids.txt"), "a") as fh:
                    fh.write(f"{os.getpid()}\\n")
                for line in sys.stdin:
                    request = json.loads(line)
                    method = request["method"]
                    result = [] if method in ("examples", "jobs") else {"version": "test"}
                    if method == "start":
                        result = {"job": {"id": "j1", "state": "running", "label": "events"}}
                    if method == "job":
                        # Only the engine that started a job knows it is running.
                        result = {"id": "j1", "state": "unknown"}
                    print(json.dumps({"id": request["id"], "ok": True, "result": result}), flush=True)
                """
            try script.write(
                to: bridge.appendingPathComponent("normet_bridge.py"), atomically: true,
                encoding: .utf8)
        }

        var pids: [pid_t] {
            let file = root.appendingPathComponent("native-mac/bridge/pids.txt")
            let text = (try? String(contentsOf: file, encoding: .utf8)) ?? ""
            return text.split(separator: "\n").compactMap { pid_t($0) }
        }

        func remove() { try? FileManager.default.removeItem(at: root) }
    }

    private func model(_ checkout: FakeCheckout) -> AppModel {
        let model = AppModel()
        model.enginePath = checkout.root.path
        return model
    }

    private func alive(_ pid: pid_t) -> Bool { kill(pid, 0) == 0 }

    private func exits(_ pid: pid_t) async -> Bool {
        for _ in 0..<250 where alive(pid) {
            try? await Task.sleep(for: .milliseconds(20))
        }
        return !alive(pid)
    }

    private func runningJob() -> JobStatus? {
        JobStatus(.object(["id": .string("j1"), "state": .string("running")]))
    }

    @Test func the_launch_runs_once() {
        let model = AppModel()
        #expect(model.beginLaunch())
        #expect(!model.beginLaunch())
    }

    @Test func connecting_again_stops_the_engine_it_replaces() async throws {
        let checkout = try FakeCheckout()
        defer { checkout.remove() }
        let model = model(checkout)
        await model.connect()
        await model.connect()
        try #require(checkout.pids.count == 2)
        #expect(await exits(checkout.pids[0]))
        #expect(alive(checkout.pids[1]))
        await model.client?.stop()
        #expect(await exits(checkout.pids[1]))
    }

    @Test func a_running_job_keeps_its_engine() async throws {
        let checkout = try FakeCheckout()
        defer { checkout.remove() }
        let model = model(checkout)
        await model.connect()
        model.job = runningJob()
        await model.connect()
        #expect(checkout.pids.count == 1)
        #expect(model.errorText != nil)
        #expect(model.busy)
        await model.client?.stop()
    }

    @Test func an_answering_assistant_keeps_its_engine() async throws {
        let checkout = try FakeCheckout()
        defer { checkout.remove() }
        let model = model(checkout)
        await model.connect()
        model.assistantSending = true
        await model.connect()
        #expect(checkout.pids.count == 1)
        #expect(model.errorText != nil)
        await model.client?.stop()
    }

    @Test func a_replaced_engine_is_not_asked_about_the_old_job() async throws {
        let checkout = try FakeCheckout()
        defer { checkout.remove() }
        let model = model(checkout)
        await model.connect()
        model.normalisedPath = "normalised.csv"
        await model.runEvents()
        try #require(model.busy)
        // The engine dies and is replaced before the next poll is due.
        let first = try #require(checkout.pids.first)
        kill(first, SIGKILL)
        for _ in 0..<250 {
            if await model.client?.isRunning != true { break }
            try? await Task.sleep(for: .milliseconds(2))
        }
        await model.connect()
        try? await Task.sleep(for: .milliseconds(1500))
        #expect(model.job == nil)
        #expect(!model.busy)
        await model.client?.stop()
    }

    @Test func an_engine_that_died_during_a_job_can_be_replaced() async throws {
        let checkout = try FakeCheckout()
        defer { checkout.remove() }
        let model = model(checkout)
        await model.connect()
        model.job = runningJob()
        let first = try #require(checkout.pids.first)
        kill(first, SIGKILL)
        #expect(await exits(first))
        // `Process` learns of the exit on its own thread.
        for _ in 0..<250 {
            if await model.client?.isRunning != true { break }
            try? await Task.sleep(for: .milliseconds(20))
        }
        await model.connect()
        #expect(checkout.pids.count == 2)
        #expect(!model.busy)
        #expect(model.errorText == nil)
        await model.client?.stop()
    }
}

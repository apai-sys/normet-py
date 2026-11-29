import Foundation
import Testing

@testable import NormetNative

/// Where the engine is found: a wrong answer here is an app that starts and
/// never connects, so the resolution rules are pinned.
@Suite("engine config")
struct EngineConfigTests {
    @Test func a_checkout_is_valid_when_its_python_and_bridge_are_there() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-engine-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("native-mac/bridge"), withIntermediateDirectories: true)
        try "".write(to: root.appendingPathComponent("native-mac/bridge/normet_bridge.py"),
                     atomically: true, encoding: .utf8)
        let config = EngineConfig(repoRoot: root.path)
        #expect(config.bridgeScript.hasSuffix("native-mac/bridge/normet_bridge.py"))
        #expect(config.srcPath.hasSuffix("/src"))
        // A checkout takes its interpreter from NORMET_PYTHON, else the conda
        // env this project is developed in: never `env`, which would treat the
        // bridge script as a command.
        #expect(config.pythonPath != "/usr/bin/env")
        #expect(!config.isBundled)
        try? FileManager.default.removeItem(at: root)
    }

    @Test func the_bundled_layout_is_recognised_by_its_manifest() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-bundled-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try "{}".write(to: root.appendingPathComponent(EngineConfig.manifestName),
                       atomically: true, encoding: .utf8)
        let config = EngineConfig(repoRoot: root.path)
        #expect(config.isBundled)
        #expect(config.pythonPath.hasSuffix("python/bin/python3"))
        try? FileManager.default.removeItem(at: root)
    }
}

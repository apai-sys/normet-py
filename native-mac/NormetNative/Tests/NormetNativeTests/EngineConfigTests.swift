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

    @Test func a_staged_copy_names_the_checkout_it_was_built_from() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-staged-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("native-mac/bridge"), withIntermediateDirectories: true)
        try "".write(to: root.appendingPathComponent("native-mac/bridge/normet_bridge.py"),
                     atomically: true, encoding: .utf8)
        try #"{"source": "/tmp/checkout"}"#.write(
            to: root.appendingPathComponent("engine-source.json"), atomically: true, encoding: .utf8)
        let config = EngineConfig(repoRoot: root.path)
        #expect(config.isStaged)
        #expect(EngineConfig.sourceCheckout(of: root.path) == "/tmp/checkout")
        // A staged bridge skips site: the editable install's `.pth` names the
        // checkout, whose listing blocks on this exFAT repository.
        let launch = config.launch()
        #expect(launch.arguments.contains("-S"))
        #expect(launch.environment["PYTHONPATH"]?.hasPrefix(config.srcPath) == true)
        try? FileManager.default.removeItem(at: root)
    }

    @Test func a_plain_checkout_is_not_staged_and_still_skips_site() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("normet-checkout-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("native-mac/bridge"), withIntermediateDirectories: true)
        try "".write(to: root.appendingPathComponent("native-mac/bridge/normet_bridge.py"),
                     atomically: true, encoding: .utf8)
        let config = EngineConfig(repoRoot: root.path)
        #expect(!config.isStaged)
        #expect(EngineConfig.sourceCheckout(of: root.path) == nil)
        // Site's editable `.pth` names the repository; the first missing-module
        // search would list it, so a checkout bridge skips site too.
        let launch = config.launch()
        #expect(launch.arguments.contains("-S"))
        #expect(launch.environment["PYTHONPATH"]?.hasPrefix(config.srcPath) == true)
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

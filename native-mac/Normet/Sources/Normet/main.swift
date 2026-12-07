import Foundation

// Headless end-to-end check without opening an AppKit window:
//     Normet --selftest [repo-root]
if let index = CommandLine.arguments.firstIndex(of: "--selftest") {
    let arg = CommandLine.arguments.count > index + 1 ? CommandLine.arguments[index + 1] : nil
    let root = (arg != nil && !(arg?.hasPrefix("--") ?? false)) ? arg : nil
    SelfTest.runBlocking(repoRoot: root)
}

// The offscreen render needs no window: drive it from AppKit's run loop, so a
// bare `swift run` binary does not depend on a WindowGroup window appearing.
if CommandLine.arguments.contains("--snapshot") {
    SnapshotHeadless.run()
}

NormetApp.main()

import Foundation

// Headless end-to-end check without opening an AppKit window:
//     NormetNative --selftest [repo-root]
if let index = CommandLine.arguments.firstIndex(of: "--selftest") {
    let arg = CommandLine.arguments.count > index + 1 ? CommandLine.arguments[index + 1] : nil
    let root = (arg != nil && !(arg?.hasPrefix("--") ?? false)) ? arg : nil
    SelfTest.runBlocking(repoRoot: root)
}

NormetNativeApp.main()

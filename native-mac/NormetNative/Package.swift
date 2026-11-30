// swift-tools-version: 6.0
import PackageDescription

// Pass SDKROOT to clang so LC_BUILD_VERSION records the host SDK rather than
// the 14.4 deployment target (avoiding legacy compatibility styling on macOS).
let sdk = Context.environment["SDKROOT"]

let package = Package(
    name: "NormetNative",
    // macOS 14.4: Swift Charts' `chartXSelection` and the `Table` column API the
    // data preview uses are only complete there.
    platforms: [.macOS("14.4")],
    targets: [
        .executableTarget(
            name: "NormetNative",
            path: "Sources/NormetNative",
            linkerSettings: sdk.map {
                [.unsafeFlags(["-Xclang-linker", "-isysroot", "-Xclang-linker", $0])]
            } ?? []
        ),
        // The logic with no view: the wire vocabulary and the drawing reduction.
        // A decoded key or a bucket edge that changes silently draws a different
        // chart without failing a build.
        .testTarget(
            name: "NormetNativeTests",
            dependencies: ["NormetNative"],
            path: "Tests/NormetNativeTests"
        ),
    ]
)

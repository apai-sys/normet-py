// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "NormetNative",
    // macOS 14.4: Swift Charts' `chartXSelection` and the `Table` column API the
    // data preview uses are only complete there.
    platforms: [.macOS("14.4")],
    targets: [
        .executableTarget(
            name: "NormetNative",
            path: "Sources/NormetNative"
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

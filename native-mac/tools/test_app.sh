#!/usr/bin/env bash
# Build and run the Swift package's tests.
#
# On an exFAT volume macOS writes an AppleDouble `._*` sidecar beside every
# file the build produces, and `codesign` inside `swift build --build-tests`
# refuses them. Placing the SwiftPM scratch directory in `$TMPDIR` (APFS)
# avoids AppleDouble sidecars completely.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)/NormetNative"
scratch="${NORMET_SWIFT_SCRATCH:-${TMPDIR:-/tmp}/normet-native-build}"
cd "$here"
swift test --scratch-path "$scratch"

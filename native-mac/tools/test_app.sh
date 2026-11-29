#!/usr/bin/env bash
# Build and run the Swift package's tests.
#
# On an exFAT volume (this checkout lives on one) macOS writes an AppleDouble
# sidecar beside every file in the bundle the build produces; `codesign`, which
# SwiftPM runs on the test bundle, refuses them, and the bundle is left without
# its executable. Building first, stripping the sidecars and then testing
# `--skip-build` runs the same tests without that step.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)/NormetNative"
cd "$here"
find .build -name '._*' -type f -delete 2>/dev/null || true
swift build --build-tests
find .build -name '._*' -type f -delete 2>/dev/null || true
swift test --skip-build

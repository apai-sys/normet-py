#!/usr/bin/env bash
# Assemble dist/Normet.app around a release build of the SwiftUI front end.
#
#   tools/build_app.sh                  # the app refers to this checkout
#   tools/build_app.sh --embed-engine   # the engine (src, bridge, python) goes inside
#   tools/build_app.sh --embed-engine --dest ~/Applications/Normet.app
#
# With --embed-engine the app is self-contained: it carries a copy of `src/`,
# `native-mac/bridge/` and the Python environment named by NORMET_PYTHON, else the
# normet conda env. That is a large bundle (the environment is gigabytes); it is
# what makes the app runnable on a machine without the checkout.
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$here/.." && pwd)"
embed=0
dest=""
while [ $# -gt 0 ]; do
    case "$1" in
        --embed-engine) embed=1; shift ;;
        --dest) dest="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

echo "== building (release)"
(cd "$here/Normet" && swift build -c release)
binary="$here/Normet/.build/release/Normet"
[ -x "$binary" ] || { echo "no binary at $binary" >&2; exit 1; }

app="${dest:-$repo/dist/Normet.app}"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$binary" "$app/Contents/MacOS/Normet"
cp "$here/Info.plist" "$app/Contents/Info.plist"
# The window's own icon (packaging/assets/normet.icns is the one the Qt app and
# the installers ship), so the Dock and the Finder show the same mark.
icon="$here/../packaging/assets/normet.icns"
if [ -f "$icon" ]; then
    cp "$icon" "$app/Contents/Resources/AppIcon.icns"
    /usr/bin/plutil -replace CFBundleIconFile -string AppIcon "$app/Contents/Info.plist" 2>/dev/null || true
fi
printf 'APPL????' > "$app/Contents/PkgInfo"

# Stage the engine on the home volume. Python lists every folder on `sys.path`
# on each import, and on this exFAT checkout a directory listing blocks in a
# launchd context (`ls`, `find`, `ditto` and Python alike) while reading files
# works; the app prefers this copy over the checkout (EngineConfig.staged).
staged="$HOME/.normet/engine"
echo "== staging the engine at $staged"
rm -rf "$staged"
mkdir -p "$staged/native-mac"
ditto "$repo/src" "$staged/src"
ditto "$repo/native-mac/bridge" "$staged/native-mac/bridge"
mkdir -p "$staged/docs/manual"
for _book in normet_manual.pdf normet_manual_zh.pdf; do
    if [ -f "$repo/docs/manual/$_book" ]; then
        cp "$repo/docs/manual/$_book" "$staged/docs/manual/$_book"
    fi
done
cat > "$staged/engine-source.json" <<JSON
{"source": "$repo", "built": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
JSON
find "$staged" -name '._*' -type f -delete

if [ "$embed" = 1 ]; then
    python="${NORMET_PYTHON:-$HOME/miniforge3/envs/normet/bin/python}"
    [ -x "$python" ] || { echo "no interpreter at $python" >&2; exit 1; }
    prefix="$("$python" -c 'import sys; print(sys.prefix)')"
    engine="$app/Contents/Resources/engine"
    mkdir -p "$engine"
    echo "== embedding the engine from $prefix"
    ditto "$repo/src" "$engine/src"
    mkdir -p "$engine/native-mac" "$engine/docs/manual"
    ditto "$repo/native-mac/bridge" "$engine/native-mac/bridge"
    for _book in normet_manual.pdf normet_manual_zh.pdf; do
        if [ -f "$repo/docs/manual/$_book" ]; then
            cp "$repo/docs/manual/$_book" "$engine/docs/manual/$_book"
        fi
    done
    ditto "$prefix" "$engine/python"
    # The copied environment's editable install still names this checkout; point
    # it at the engine's own `src/` so the bundle never reads the build machine.
    for pth in "$engine/python"/lib/python*/site-packages/__editable__.normet-*.pth; do
        [ -f "$pth" ] && printf '%s\n' "$engine/src" > "$pth"
    done
    cat > "$engine/engine-manifest.json" <<JSON
{"python": "python/bin/python3", "src": "src", "bridge": "native-mac/bridge/normet_bridge.py",
 "built": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
JSON
fi

# On exFAT, macOS keeps extended attributes in `._*` sidecar files, and
# `codesign` rejects the one beside the executable as an unsigned subcomponent.
# Only the bundle assembled above is cleaned.
find "$app" -name '._*' -type f -delete

# The app is unsigned; an ad-hoc signature is enough to launch it locally.
codesign --force --sign - --timestamp=none "$app" >/dev/null 2>&1 || \
    echo "note: ad-hoc signing failed; macOS may still run it"

if [ "$embed" = 1 ]; then
    echo "== $(du -sh "$app" | cut -f1) at $app (self-contained)"
fi
echo "built $app"

#!/usr/bin/env bash
# Package a built Normet.app as a disk image, the way the app is handed over.
#
#   tools/build_dmg.sh                                   # ~/Applications/Normet.app
#   tools/build_dmg.sh --app dist/Normet-standalone.app --out dist/Normet.dmg
#
# The image holds the app and a link to /Applications; the volume name is the
# app's name. UDZO (compressed, read-only): the 2.5 GB bundle becomes 1.4 GB.
# The app inside is ad-hoc signed, so a machine that downloads the image
# will still be asked to allow it once — a Developer ID and notarization are a
# separate step (cume's tools/sign_notarize_native.sh is the model).
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$here/.." && pwd)"
app="$HOME/Applications/Normet.app"
out=""

while [ $# -gt 0 ]; do
    case "$1" in
        --app) app="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -d "$app" ] || { echo "no app at $app (build one first)" >&2; exit 1; }
# dist/Normet-standalone.app is a symlink to the installed bundle, and ditto copies
# a symlink as a link; the image must hold the app itself, under its real name.
app="$(cd "$app" && pwd -P)"
version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' \
    "$app/Contents/Info.plist" 2>/dev/null || echo 0)"
name="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleName' \
    "$app/Contents/Info.plist" 2>/dev/null || echo Normet)"
[ -n "$out" ] || out="$repo/dist/${name}-${version}.dmg"

# Staged in a temporary folder on the boot volume: hdiutil on an exFAT source
# copies file by file, and the /Applications link must survive.
staging="$(mktemp -d "${TMPDIR:-/tmp}/normet-dmg.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
echo "== staging $(du -sh "$app" | cut -f1) from $app"
ditto "$app" "$staging/$(basename "$app")"
ln -s /Applications "$staging/Applications"

mkdir -p "$(dirname "$out")"
rm -f "$out"
echo "== creating $out"
hdiutil create -volname "$name $version" -srcfolder "$staging" -ov -format UDZO "$out" >/dev/null
hdiutil verify "$out" >/dev/null
echo "== $(du -sh "$out" | cut -f1) at $out"

# The image must hold a runnable app: attach, check the signature of what is
# inside, and detach.
mountpoint="$(mktemp -d "${TMPDIR:-/tmp}/normet-mnt.XXXXXX")"
hdiutil attach "$out" -mountpoint "$mountpoint" -nobrowse -readonly >/dev/null
if codesign --verify --deep --strict "$mountpoint/$(basename "$app")" 2>/dev/null; then
    echo "== the app inside verifies"
else
    echo "== note: the app inside does not verify (ad-hoc signatures may not)"
fi
[ -x "$mountpoint/$(basename "$app")/Contents/MacOS/NormetNative" ] || {
    echo "the image holds no executable" >&2; exit 1; }
hdiutil detach "$mountpoint" >/dev/null
rmdir "$mountpoint" 2>/dev/null || true
echo "built $out"

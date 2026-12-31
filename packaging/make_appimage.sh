#!/usr/bin/env bash
# Wrap the PyInstaller folder (build/out/SketchCAD) as one runnable file: SketchCAD-<version>-x86_64.AppImage
# Usage: packaging/make_appimage.sh VERSION APPIMAGETOOL
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
dir="$root/build/AppDir"
rm -rf "$dir"
mkdir -p "$dir/usr/share/applications" "$dir/usr/share/icons/hicolor/256x256/apps"
cp -r "$root/build/out/SketchCAD" "$dir/usr/app"
cp "$here/sketchcad.desktop" "$dir/"
cp "$here/sketchcad.desktop" "$dir/usr/share/applications/"
cp "$here/sketchcad.png" "$dir/"
cp "$here/sketchcad.png" "$dir/usr/share/icons/hicolor/256x256/apps/"
cat > "$dir/AppRun" <<'RUN'
#!/bin/sh
here="$(dirname "$(readlink -f "$0")")"
exec "$here/usr/app/SketchCAD" "$@"
RUN
chmod +x "$dir/AppRun"
mkdir -p "$root/build/release"
ARCH=x86_64 "$2" --no-appstream "$dir" "$root/build/release/SketchCAD-$1-Linux-x86_64.AppImage"

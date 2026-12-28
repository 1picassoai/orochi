#!/bin/bash
# Build native macOS Apple Silicon (arm64) release artifacts for OROCHI:
#   1. dist/OROCHI-v<ver>-macos-arm64.dmg (+ .sha256)  — native macOS disk image (recommended)
#   2. dist/OROCHI-v<ver>-macos-arm64.pkg (+ .sha256)  — native macOS GUI + CLI installer (/usr/local/bin/orochi + /Applications/OROCHI.app)
#   3. dist/orochi-v<ver>-macos-arm64     (+ .sha256)  — standalone < 1 MB single binary (matches Linux/Windows)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VER="${1:-0.3.1}"
VER="${VER#v}"
V="v$VER"
DIST="$ROOT/dist"
STAGE="$ROOT/build/pkg-stage"

if [ ! -f "$ROOT/build/orochi" ]; then
  echo "[package] building build/orochi..."
  make -j4
fi

BIN="$ROOT/build/orochi"
FILE_INFO="$(file "$BIN")"
if [[ "$FILE_INFO" != *"arm64"* ]]; then
  echo "[package] error: $BIN is not an arm64 Mach-O binary ($FILE_INFO)" >&2
  exit 1
fi
echo "[package] verified binary: $FILE_INFO"

# Check for leaked local home directory paths
if strings "$BIN" | grep -q "$HOME"; then
  echo "[package] warning: $HOME path string found in binary — rebuilding with -ffile-prefix-map..."
  make clean && CXXFLAGS="-ffile-prefix-map=$ROOT=/orochi -ffile-prefix-map=$HOME=/build" make -j8
fi

echo "[package] running build/orochi probe..."
"$BIN" probe

mkdir -p "$DIST"
# Remove legacy tarball artifacts if present
rm -f "$DIST"/orochi-*-macos-arm64.tar.gz "$DIST"/orochi-*-macos-arm64.tar.gz.sha256

# 1. Standalone single binary (< 1 MB) + SHA-256
RAW_NAME="orochi-$V-macos-arm64"
cp "$BIN" "$DIST/$RAW_NAME"
chmod 755 "$DIST/$RAW_NAME"
strip -x "$DIST/$RAW_NAME"
codesign --force --sign - "$DIST/$RAW_NAME" >/dev/null 2>&1
(cd "$DIST" && shasum -a 256 "$RAW_NAME" > "$RAW_NAME.sha256")
echo "[package] built $DIST/$RAW_NAME"

# 2. Stage payload for native macOS .pkg installer
rm -rf "$STAGE"
PKGROOT="$STAGE/root"
SCRIPTS="$STAGE/scripts"
mkdir -p \
  "$PKGROOT/usr/local/bin" \
  "$PKGROOT/Library/Application Support/OROCHI/bin" \
  "$PKGROOT/Applications/OROCHI.app/Contents/MacOS" \
  "$PKGROOT/Applications/OROCHI.app/Contents/Resources" \
  "$SCRIPTS"

cp "$BIN" "$PKGROOT/Library/Application Support/OROCHI/bin/orochi"
cp "$ROOT/LICENSE" "$ROOT/README.md" "$PKGROOT/Library/Application Support/OROCHI/"
[ -f "$ROOT/RELEASE_NOTES_$V.md" ] && cp "$ROOT/RELEASE_NOTES_$V.md" "$PKGROOT/Library/Application Support/OROCHI/"

chmod 755 "$PKGROOT/Library/Application Support/OROCHI/bin/orochi"
strip -x "$PKGROOT/Library/Application Support/OROCHI/bin/orochi"
ln -sf "/Library/Application Support/OROCHI/bin/orochi" "$PKGROOT/usr/local/bin/orochi"

# OROCHI.app launcher (opens Terminal with hardware probe & quick-start commands)
cat > "$PKGROOT/Applications/OROCHI.app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>OROCHI</string>
  <key>CFBundleDisplayName</key><string>OROCHI</string>
  <key>CFBundleIdentifier</key><string>ai.1picasso.orochi</string>
  <key>CFBundleVersion</key><string>$VER</string>
  <key>CFBundleShortVersionString</key><string>$VER</string>
  <key>CFBundleExecutable</key><string>OrochiLauncher</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>15.0</string>
  <key>LSArchitecturePriority</key><array><string>arm64</string></array>
</dict>
</plist>
EOF

cat > "$PKGROOT/Applications/OROCHI.app/Contents/MacOS/OrochiLauncher" <<'EOF'
#!/bin/bash
osascript <<'OSA'
tell application "Terminal"
  activate
  do script "clear; echo 'OROCHI — Native Apple Silicon Metal 4.0 LLM Engine'; echo ''; orochi probe; echo ''; echo 'Quick Start (30B Dense + DFlash-2 on 16 GB Apple Silicon):'; echo '  orochi serve /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --draft /path/to/Muse-Glimmer-1.5-30B-assistant --hot 0 --warm 3 --ctx 8192 --cascade 100 --port 8085'; echo ''; echo 'Then open http://127.0.0.1:8085 or connect Claude Code:'; echo '  ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=orochi claude'"
end tell
OSA
EOF
chmod 755 "$PKGROOT/Applications/OROCHI.app/Contents/MacOS/OrochiLauncher"

# Ad-hoc sign binary & .app bundle
codesign --force --sign - "$PKGROOT/Library/Application Support/OROCHI/bin/orochi" >/dev/null 2>&1
codesign --force --deep --sign - "$PKGROOT/Applications/OROCHI.app" >/dev/null 2>&1

cat > "$SCRIPTS/postinstall" <<'EOF'
#!/bin/bash
set -e
chmod 755 "/Library/Application Support/OROCHI/bin/orochi"
exit 0
EOF
chmod 755 "$SCRIPTS/postinstall"

COMP_PKG="$STAGE/OROCHI-component.pkg"
PKG_NAME="OROCHI-$V-macos-arm64.pkg"

pkgbuild \
  --root "$PKGROOT" \
  --scripts "$SCRIPTS" \
  --identifier "ai.1picasso.orochi.pkg" \
  --version "$VER" \
  --install-location "/" \
  "$COMP_PKG" >/dev/null

cat > "$STAGE/welcome.txt" <<EOF
OROCHI $V for Apple Silicon (M1-M5)

Native Pure C++17 + Metal 4.0 LLM Inference Engine (< 1 MB single binary).
Run 30B dense models locally on a base 16 GB Mac at 24-50 tok/s lossless coding with OpenAI and Claude Code APIs plus a built-in Web Chat UI.

This installer places:
  - /usr/local/bin/orochi (native arm64 Metal 4.0 / Metal 3 CLI & server)
  - /Applications/OROCHI.app (Terminal launcher & hardware probe)

Apache-2.0 Open Source — github.com/1picassoai/orochi
EOF

cat > "$STAGE/conclusion.txt" <<EOF
OROCHI $V is installed.

Verify your Apple Silicon Metal pipelines:
  orochi probe

Start serving a 30B dense GGUF + DFlash-2 locally:
  orochi serve /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
    --draft /path/to/Muse-Glimmer-1.5-30B-assistant \
    --hot 0 --warm 3 --ctx 8192 --cascade 100 --port 8085

Open http://127.0.0.1:8085 for the Web Chat UI, or point Claude Code at:
  ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=orochi claude
EOF

cat > "$STAGE/distribution.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>OROCHI $V</title>
  <welcome file="welcome.txt" mime-type="text/plain"/>
  <license file="LICENSE" mime-type="text/plain"/>
  <conclusion file="conclusion.txt" mime-type="text/plain"/>
  <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
  <choices-outline>
    <line choice="default">
      <line choice="ai.1picasso.orochi.pkg"/>
    </line>
  </choices-outline>
  <choice id="default"/>
  <choice id="ai.1picasso.orochi.pkg" visible="false">
    <pkg-ref id="ai.1picasso.orochi.pkg"/>
  </choice>
  <pkg-ref id="ai.1picasso.orochi.pkg" version="$VER" onConclusion="none">OROCHI-component.pkg</pkg-ref>
</installer-gui-script>
EOF
cp "$ROOT/LICENSE" "$STAGE/LICENSE"

productbuild \
  --distribution "$STAGE/distribution.xml" \
  --resources "$STAGE" \
  --package-path "$STAGE" \
  "$DIST/$PKG_NAME" >/dev/null

(cd "$DIST" && shasum -a 256 "$PKG_NAME" > "$PKG_NAME.sha256")
echo "[package] built $DIST/$PKG_NAME"

# 3. Distributable macOS .dmg disk image
DMG_STAGE="$STAGE/dmg"
DMG_NAME="OROCHI-$V-macos-arm64.dmg"
mkdir -p "$DMG_STAGE"
cp "$DIST/$PKG_NAME" "$DMG_STAGE/"
cp "$ROOT/LICENSE" "$DMG_STAGE/LICENSE.txt"
cat > "$DMG_STAGE/README.txt" <<EOF
OROCHI $V for Apple Silicon (M1-M5, Native Metal 4.0 / Metal 3)

1. Double-click $PKG_NAME (or run: sudo installer -pkg $PKG_NAME -target /)
   This installs /usr/local/bin/orochi and /Applications/OROCHI.app.

2. Verify Metal pipelines:
     orochi probe

3. Serve Muse-Glimmer-1.5 30B Dense + DFlash-2 on 16 GB Apple Silicon:
     orochi serve /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \\
       --draft /path/to/Muse-Glimmer-1.5-30B-assistant \\
       --hot 0 --warm 3 --ctx 8192 --cascade 100 --port 8085

4. Open http://127.0.0.1:8085 for the Web Chat UI, or connect Claude Code:
     ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=orochi claude

Apache-2.0 Open Source — https://github.com/1picassoai/orochi
EOF

rm -f "$DIST/$DMG_NAME"
hdiutil create -volname "OROCHI $V" -srcfolder "$DMG_STAGE" -ov -format UDZO "$DIST/$DMG_NAME" >/dev/null
hdiutil verify "$DIST/$DMG_NAME" >/dev/null
(cd "$DIST" && shasum -a 256 "$DMG_NAME" > "$DMG_NAME.sha256")
echo "[package] built & verified $DIST/$DMG_NAME"

echo ""
echo "=== OROCHI $V macOS RELEASE ARTIFACTS READY ==="
ls -lh "$DIST"
cat "$DIST/$DMG_NAME.sha256" "$DIST/$PKG_NAME.sha256" "$DIST/$RAW_NAME.sha256"

#!/usr/bin/env bash
# Сборка установочного пакета .deb для Ubuntu.
#   ./scripts/build_deb.sh            -> dist/meeting-coach_<версия>_all.deb
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${VERSION:-0.2.0}"
PKG="meeting-coach"
STAGE="$ROOT_DIR/dist/${PKG}_${VERSION}_all"
APP="$STAGE/opt/${PKG}"

command -v dpkg-deb >/dev/null || { echo "нужен dpkg-deb (пакет dpkg)"; exit 1; }

rm -rf "$STAGE"
mkdir -p "$APP" \
         "$STAGE/DEBIAN" \
         "$STAGE/usr/bin" \
         "$STAGE/usr/share/applications" \
         "$STAGE/usr/share/icons/hicolor/scalable/apps" \
         "$STAGE/usr/share/doc/${PKG}"

# --- файлы приложения ---
cp -r "$ROOT_DIR/app" "$APP/app"
cp "$ROOT_DIR/index.html" "$ROOT_DIR/run.py" "$ROOT_DIR/requirements.txt" "$APP/"
cp -r "$ROOT_DIR/kb" "$ROOT_DIR/demo" "$APP/"
find "$APP" -name '__pycache__' -type d -prune -exec rm -rf {} +
find "$APP" -name '*.pyc' -delete

# --- ярлык, иконка, лаунчер ---
install -m 0755 "$ROOT_DIR/packaging/meeting-coach" "$STAGE/usr/bin/meeting-coach"
install -m 0644 "$ROOT_DIR/packaging/meeting-coach.desktop" "$STAGE/usr/share/applications/meeting-coach.desktop"
install -m 0644 "$ROOT_DIR/packaging/meeting-coach.svg" \
  "$STAGE/usr/share/icons/hicolor/scalable/apps/meeting-coach.svg"

if [ -f "$ROOT_DIR/docs/РУКОВОДСТВО.md" ]; then
  install -m 0644 "$ROOT_DIR/docs/РУКОВОДСТВО.md" "$STAGE/usr/share/doc/${PKG}/РУКОВОДСТВО.md"
fi

cat > "$STAGE/DEBIAN/control" <<EOF
Package: ${PKG}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: all
Depends: python3 (>= 3.10), python3-venv, pulseaudio-utils
Recommends: pulseaudio | pipewire-pulse
Maintainer: Meeting Coach <support@example.com>
Installed-Size: $(du -sk "$STAGE" | cut -f1)
Description: Подсказки из базы знаний во время звонка с клиентом
 Meeting Coach слушает звук созвона на этом компьютере, распознаёт речь
 локально и показывает менеджеру короткую реплику со ссылкой на документ.
 Аудио и текст не покидают машину.
EOF

cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications 2>/dev/null || true
fi
exit 0
EOF
chmod 0755 "$STAGE/DEBIAN/postinst"

dpkg-deb --build --root-owner-group "$STAGE" "$ROOT_DIR/dist/${PKG}_${VERSION}_all.deb"
echo "готово: dist/${PKG}_${VERSION}_all.deb"

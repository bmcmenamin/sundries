#!/usr/bin/env bash
# Build and install Asterisk from source (Debian 13 has no package). Skips if already installed.
# To upgrade: change VERSION and SHA256, then run `make phone` again.
set -euo pipefail
VERSION=22.12.0
SHA256=f8b2ba98aac6c4ff3376bc0a2868bea6ed577ca684efb7ec739ae6e8ce6e35e2
SUDO=""
[ "$(id -u)" = 0 ] || SUDO=sudo

if [ "$(/usr/sbin/asterisk -V 2>/dev/null || true)" = "Asterisk $VERSION" ]; then
  echo "== Asterisk $VERSION already installed"
  exit 0
fi

echo "== build tools and libraries"
$SUDO apt-get update -q
$SUDO apt-get install -y -q build-essential curl bzip2 patch pkg-config \
  libedit-dev uuid-dev libxml2-dev libsqlite3-dev libssl-dev libjansson-dev

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

echo "== download Asterisk $VERSION"
curl -fsSL -o "$BUILD/asterisk.tar.gz" \
  "https://downloads.asterisk.org/pub/telephony/asterisk/releases/asterisk-$VERSION.tar.gz"
echo "$SHA256  $BUILD/asterisk.tar.gz" | sha256sum -c -
tar -xzf "$BUILD/asterisk.tar.gz" -C "$BUILD"

echo "== compile (several minutes)"
SRC="$BUILD/asterisk-$VERSION"
(cd "$SRC" && ./configure --with-pjproject-bundled >/dev/null)
make -C "$SRC" menuselect.makeopts >/dev/null
# the default CPU tuning (-march=native) is not portable; turn it off
(cd "$SRC" && menuselect/menuselect --disable BUILD_NATIVE menuselect.makeopts)
make -C "$SRC" -j"$(nproc)" >/dev/null
$SUDO make -C "$SRC" install >/dev/null
echo "== installed $(/usr/sbin/asterisk -V)"

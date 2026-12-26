#!/usr/bin/env bash
# Install or update the phone line. Run on the Pi (`make phone` from the Mac does it).
# Safe to run again. Needs dong.mp3 and phone.env in ~/carillon-data/phone.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
DATA="${PHONE_DATA:-$HOME/carillon-data/phone}"
ETC=/etc/asterisk-dongtower
SOUNDS=/var/lib/asterisk/sounds/dongtower
SUDO=""
[ "$(id -u)" = 0 ] || SUDO=sudo

mkdir -p "$DATA"
if [ ! -f "$DATA/phone.env" ]; then
  install -m 600 "$DIR/phone.env.example" "$DATA/phone.env"
  echo "== fill in $DATA/phone.env, then run this again"
  exit 1
fi
[ -f "$DATA/dong.mp3" ] || { echo "missing $DATA/dong.mp3"; exit 1; }
set -a
. "$DATA/phone.env"
set +a
: "${PHONE_SERVER:?}" "${TOWER_USER:?}" "${TOWER_PASSWORD:?set it in $DATA/phone.env}"
export PHONE_HOST="${PHONE_SERVER%%:*}"

bash "$DIR/build_asterisk.sh"
$SUDO apt-get install -y -q ffmpeg gettext-base curl

echo "== asterisk user and folders"
id asterisk >/dev/null 2>&1 || $SUDO useradd --system --user-group --home-dir /var/lib/asterisk --shell /usr/sbin/nologin asterisk
$SUDO install -d -o asterisk -g asterisk /var/lib/asterisk /var/log/asterisk /var/spool/asterisk
$SUDO install -d "$ETC" "$SOUNDS"

echo "== config and sound"
for f in asterisk.conf modules.conf logger.conf extensions.conf; do
  $SUDO install -m 644 "$DIR/asterisk/$f" "$ETC/$f"
done
# holds the password: readable by root and asterisk only
envsubst '$PHONE_SERVER $PHONE_HOST $TOWER_USER $TOWER_PASSWORD' <"$DIR/asterisk/pjsip.conf.in" \
  | $SUDO install -m 640 -g asterisk /dev/stdin "$ETC/pjsip.conf"
$SUDO ffmpeg -loglevel error -y -i "$DATA/dong.mp3" -ar 8000 -ac 1 -acodec pcm_s16le "$SOUNDS/dong.wav"

if [ -d /run/systemd/system ]; then
  echo "== service"
  $SUDO install -m 644 "$DIR/dialadong.service" /etc/systemd/system/dialadong.service
  $SUDO systemctl daemon-reload
  $SUDO systemctl enable dialadong
  $SUDO systemctl restart dialadong
fi
echo "== done"

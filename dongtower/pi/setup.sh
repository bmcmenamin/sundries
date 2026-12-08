#!/usr/bin/env bash
# One-time Pi setup. Run from the project folder:  bash pi/setup.sh
# Safe to run again. Afterwards the page is at https://dongtower.local
set -euo pipefail
NAME=dongtower
DIR="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="$(id -un)"

echo "== packages"
sudo apt-get update -q
sudo apt-get install -y -q ffmpeg python3-venv openssl avahi-daemon teensy-loader-cli

echo "== USB rules for the Teensy"
sudo cp "$DIR/pi/49-teensy.rules" /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger

echo "== hostname -> $NAME (announced on the network as $NAME.local)"
if [ "$(hostname)" != "$NAME" ]; then
  if command -v raspi-config >/dev/null; then
    sudo raspi-config nonint do_hostname "$NAME"
  else
    sudo hostnamectl set-hostname "$NAME"
    sudo sed -i "s/127.0.1.1.*/127.0.1.1\t$NAME/" /etc/hosts
  fi
  RENAMED=1
fi
sudo systemctl enable --now avahi-daemon

echo "== python environment"
python3 -m venv "$DIR/.venv"
"$DIR/.venv/bin/pip" install -q -r "$DIR/requirements.txt"

echo "== serial port access for $USER_NAME"
sudo usermod -aG dialout "$USER_NAME"

echo "== service"
sed -e "s#/home/pi/carillon#$DIR#g" -e "s#/home/pi/carillon-data#$HOME/carillon-data#g" \
    -e "s#^User=pi#User=$USER_NAME#" "$DIR/pi/carillon.service" | sudo tee /etc/systemd/system/carillon.service >/dev/null
mkdir -p "$HOME/carillon-data/songs"
sudo systemctl daemon-reload
sudo systemctl enable carillon

if [ "${RENAMED:-}" = 1 ]; then
  echo "== renamed: rebooting so the new name takes effect"
  echo "   afterwards open https://$NAME.local   (songs go in $HOME/carillon-data/songs)"
  sudo reboot
else
  sudo systemctl restart carillon
  echo "== done: https://$NAME.local   (songs go in $HOME/carillon-data/songs)"
fi

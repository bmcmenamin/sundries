#!/usr/bin/env bash
# Make the card read-only so the Pi can be switched off at the wall:  bash pi/lock.sh
# Run it (`make lock`) when you can reach the Pi: it changes how the Pi boots.
# Deletes the schedules, test recordings and unused profiles, then restarts the Pi.
set -euo pipefail
CARD=/media/root-ro
DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$HOME/carillon-data"

if mountpoint -q "$CARD"; then echo "== already locked"; exit 0; fi

echo "This deletes all schedules, test recordings and profiles except the one in use,"
echo "then restarts the Pi. Be somewhere you can reach it in case it doesn't come back."
read -r -p "Type yes to go on: " answer
[ "$answer" = yes ] || { echo "nothing changed"; exit 1; }

echo "== overlayroot"
sudo apt-get update -q
sudo apt-get install -y -q overlayroot
[ -d "/lib/modules/$(uname -r)" ] || { echo "a new kernel is installed: restart the Pi, then run this again"; exit 1; }
sudo modprobe overlay
sudo update-initramfs -u
case "$(uname -r)" in *2712*) image=initramfs_2712;; *) image=initramfs8;; esac
lsinitramfs "/boot/firmware/$image" | grep scripts/init-bottom/overlayroot >/dev/null ||
  { echo "overlayroot is not in the boot image ($image); not locking"; exit 1; }

echo "== swap in compressed memory only (a swap file can't live on a read-only card)"
sudo mkdir -p /etc/rpi/swap.conf.d
printf '[Main]\nMechanism=zram\n' | sudo tee /etc/rpi/swap.conf.d/90-dongtower.conf >/dev/null

echo "== tidy the tower's data"
STAGE="$(mktemp -d)"
sudo systemctl stop carillon
trap 'rm -rf "$STAGE"; sudo systemctl start carillon' EXIT
python3 "$DIR/pi/keep.py" "$DATA" "$STAGE"
for d in profiles recordings; do
  rsync -a --delete "$STAGE/$d/" "$DATA/$d/"
done
rsync -a "$STAGE/schedule.db" "$DATA/"

echo "== lock"
sudo raspi-config nonint do_overlayfs 0
grep -q 'overlayroot=tmpfs' /boot/firmware/cmdline.txt || { echo "raspi-config did not lock the card"; exit 1; }
sync
trap - EXIT
rm -rf "$STAGE"
echo "== restarting; afterwards \`make lock-status\` should say locked"
sudo reboot

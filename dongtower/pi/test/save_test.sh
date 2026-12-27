#!/usr/bin/env bash
# A pretend locked Pi: an ext4 "card" mounted read-only under a memory overlay, laid out the
# way overlayroot does it. Each "boot" starts with empty memory, so it is also a power cut.
set -euo pipefail
truncate -s 1500M /card.img
mkfs.ext4 -q /card.img
mkdir -p /ro /mem /merged
mount -o loop /card.img /ro
cp -a --one-file-system /bin /etc /home /lib* /root /sbin /test /usr /var /ro/
mkdir -p /ro/proc /ro/sys /ro/dev /ro/tmp /ro/media/root-ro
chmod 1777 /ro/tmp
mount -o remount,ro /ro

boot() {
  mount -t tmpfs tmpfs /mem
  mkdir /mem/upper /mem/work
  mount -t overlay overlay -o lowerdir=/ro,upperdir=/mem/upper,workdir=/mem/work /merged
  mount --bind /ro /merged/media/root-ro
  mount -t proc proc /merged/proc
  mount --bind /dev /merged/dev
  # uses the database all the time, through the server's own code
  chroot /merged su dong -c "exec python3 /test/save_test.py serve" &
  sleep 2
}
power_cut() {
  pkill -f 'save_test.py serve'
  wait || true
  umount /merged/dev /merged/proc /merged/media/root-ro /merged /mem
}
as_dong() { chroot /merged su dong -c "$*"; }

boot
as_dong "python3 /test/save_test.py fill"
as_dong "bash ~/carillon/pi/save.sh"
as_dong "python3 /test/save_test.py locked"
as_dong "python3 /test/save_test.py scribble"
power_cut

boot
as_dong "python3 /test/save_test.py check"
# a second save must remove a deleted song from the card
as_dong "rm ~/carillon-data/songs/b.mid"
# and a deploy that replaces the save script itself must still lock the card
as_dong "cd ~/carillon/pi && cp save.sh new && echo '# v2' >>new && mv new save.sh"
as_dong "bash ~/carillon/pi/save.sh"
as_dong "python3 /test/save_test.py locked"
power_cut

boot
as_dong "test ! -e ~/carillon-data/songs/b.mid"
as_dong "test -e ~/carillon-data/songs/a.mid"
as_dong "grep -q v2 ~/carillon/pi/save.sh"
power_cut
umount /ro
e2fsck -fn /card.img
echo "read-only save: all passed"

# Debian 13, like the Pi. Build from the dongtower folder:
#   docker build -f pi/test/Dockerfile -t dongtower-readonly .
FROM debian:trixie
RUN apt-get update -q && apt-get install -y -q python3 rsync sudo e2fsprogs procps
RUN useradd -m dong && echo 'dong ALL=(ALL) NOPASSWD: ALL' >/etc/sudoers.d/dong
COPY pi /home/dong/carillon/pi
COPY carillon/library.py /home/dong/carillon/library.py
RUN chown -R dong:dong /home/dong
COPY pi/test/save_test.sh pi/test/save_test.py /test/
CMD ["bash", "/test/save_test.sh"]

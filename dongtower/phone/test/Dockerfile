# Debian 13, like the Pi. Build from the dongtower folder:
#   docker build -f phone/test/Dockerfile -t dongtower-phone .
FROM debian:trixie
RUN apt-get update -q && apt-get install -y -q ffmpeg gettext-base python3 curl ca-certificates
COPY phone/build_asterisk.sh /tmp/build_asterisk.sh
RUN bash /tmp/build_asterisk.sh
COPY phone /app/phone
CMD ["python3", "/app/phone/test/call_test.py"]

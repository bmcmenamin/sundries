"""A real call through the installed phone line, inside the test container (see Dockerfile).

A second Asterisk plays voip.ms: the tower line registers with it, it calls the line and
records what it hears, and a stub tower server notes when the song request arrives.
"""
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path("/tmp/calltest")
VOIP = ROOT / "voip"
USER, PASSWORD = "000000_tower", "test-pa$$ word"
TOWER_CONF = "/etc/asterisk-dongtower/asterisk.conf"
requests: list[tuple[float, str, str]] = []
fails: list[str] = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    fails.extend([] if cond else [msg])


class Tower(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        requests.append((time.monotonic(), self.path, body))
        self.send_response(200)
        self.end_headers()


def wait_for(fn, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(0.2)
    return False


def cli(conf, command):
    return subprocess.run(["asterisk", "-C", str(conf), "-rx", command],
                          capture_output=True, text=True).stdout


def write_fake_voip():
    """The stand-in for voip.ms: one sub-account that the tower line registers to."""
    for d in ("etc", "run", "lib", "log", "spool"):
        (VOIP / d).mkdir(parents=True, exist_ok=True)
    (VOIP / "etc" / "asterisk.conf").write_text(f"""[directories]
astetcdir => {VOIP}/etc
astmoddir => /usr/lib/asterisk/modules
astvarlibdir => {VOIP}/lib
astdbdir => {VOIP}/lib
astdatadir => /var/lib/asterisk
astrundir => {VOIP}/run
astlogdir => {VOIP}/log
astspooldir => {VOIP}/spool
""")
    (VOIP / "etc" / "modules.conf").write_text("[modules]\nautoload = yes\nnoload => chan_console.so\n")
    (VOIP / "etc" / "pjsip.conf").write_text(f"""[udp]
type = transport
protocol = udp
bind = 127.0.0.1:5070
[{USER}]
type = endpoint
context = none
disallow = all
allow = ulaw
auth = {USER}
aors = {USER}
[{USER}]
type = auth
auth_type = userpass
username = {USER}
password = {PASSWORD}
[{USER}]
type = aor
max_contacts = 1
""")
    (VOIP / "etc" / "rtp.conf").write_text("[general]\nrtpstart = 30000\nrtpend = 30100\n")


def main():
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "phone.env").write_text(f"PHONE_SERVER='127.0.0.1:5070'\nTOWER_USER='{USER}'\nTOWER_PASSWORD='{PASSWORD}'\n")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.8",
                    str(data / "dong.mp3")], check=True)
    subprocess.run(["bash", "/app/phone/install.sh"], env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
                   "HOME": "/root", "PHONE_DATA": str(data)}, check=True)

    server = HTTPServer(("127.0.0.1", 80), Tower)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    write_fake_voip()
    voip_conf = VOIP / "etc" / "asterisk.conf"
    Path("/run/asterisk").mkdir(exist_ok=True)
    subprocess.run(["chown", "asterisk:asterisk", "/run/asterisk"], check=True)
    logs = {name: (ROOT / f"{name}.log").open("w") for name in ("voip", "tower")}
    procs = [subprocess.Popen(["asterisk", "-f", "-C", str(voip_conf)], stdout=logs["voip"], stderr=subprocess.STDOUT)]
    time.sleep(4)
    procs.append(subprocess.Popen(["asterisk", "-f", "-U", "asterisk", "-G", "asterisk", "-C", TOWER_CONF],
                                  stdout=logs["tower"], stderr=subprocess.STDOUT))
    try:
        check(wait_for(lambda: f"{USER}/sip:dong@" in cli(voip_conf, "pjsip show contacts"), 30),
              "tower line registers with its password")
        heard = ROOT / "heard.wav"
        called = time.monotonic()
        cli(voip_conf, f"channel originate PJSIP/{USER} application Record {heard},0,20,k")   # k: keep it on hangup
        check(wait_for(lambda: requests, 20), "a song is requested after the call")
        if requests:
            at, path, body = requests[0]
            check(path == "/api/queue/random" and '"phone"' in body, f"request: {path} {body}")
            check(at - called >= 0.5 + 1.8 + 1 - 0.2, f"not before the dong plus the pause ({at - called:.1f}s)")
        time.sleep(1)
        with wave.open(str(heard)) as w:
            frames = w.readframes(w.getnframes())
            loud = sum(1 for i in range(1, len(frames), 2) if frames[i] not in (0, 255)) / w.getframerate()
        check(1.5 < loud < 2.2, f"the caller heard the dong ({loud:.1f}s of sound)")
        check(len(requests) == 1, "one call, one song")

        called = time.monotonic()
        cli(voip_conf, f"channel originate PJSIP/{USER} application Wait 1")   # caller hangs up mid-dong
        check(wait_for(lambda: len(requests) == 2, 20), "caller hanging up early still requests a song")
        if len(requests) == 2:
            after = requests[1][0] - called
            check(1 + 1 - 0.2 <= after < 3.0, f"1 s after the caller hung up ({after:.1f}s after dialling)")
    finally:
        for p in procs:
            p.terminate()
        if fails:
            for name in logs:
                print(f"---- {name} log\n" + (ROOT / f"{name}.log").read_text()[-4000:])
    print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

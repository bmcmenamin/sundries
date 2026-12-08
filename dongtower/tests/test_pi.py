"""End-to-end test of the Pi side with a fake Teensy: python3 tests/test_pi.py"""
import io
import json
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from carillon import sim
from carillon.station import Station
from carillon.teensy import FakeLink
from carillon.web import create_app
from make_test_midis import main as make_midis, write

fails = 0


def check(cond, msg):
    global fails
    print(("  ok   " if cond else "  FAIL ") + msg)
    fails += 0 if cond else 1


def wait_for(fn, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


tmp = Path(tempfile.mkdtemp())
midis = tmp / "midis"
make_midis(midis)
# a short song for timing checks: 8 notes, 250 ms apart, all different pitches
write(midis / "short.mid", [(i * 0.5, 60 + i * 2, 0.5) for i in range(8)], bpm=120)

link = FakeLink()
st = Station(tmp / "data", link, check_clock=lambda: True)
app = create_app(st)
c = app.test_client()

print("status / teensy config")
s = c.get("/api/status").get_json()
check(s["teensy"]["connected"] and s["profile"]["assumed"], "status shows fake teensy + assumed profile")
check(wait_for(lambda: link.rearm[0] == 250 and 55 in link.map, 5), "profile pushed to teensy on connect")
check(c.get("/").status_code == 200 and b"Dial-a-Dong" in c.get("/").data, "control page served")

print("songs")
import shutil
from carillon import validate as V
songs = tmp / "data" / "songs"
for n in ("westminster.mid", "short.mid", "ode.mid"):     # fitted copies, same names
    V.fit(midis / n, st.profile(), songs / n)
shutil.copy(midis / "westminster.mid", songs / "westminster-raw.mid")   # not fitted
shutil.copy(midis / "stress.mid", songs / "stress.mid")
(songs / "junk.mid").write_bytes(b"not midi")
(songs / "notes.txt").write_text("ignored")
r = {x["name"]: x["status"] for x in c.get("/api/songs").get_json()}
check(r == {"junk.mid": "ERROR", "ode.mid": "PASS", "short.mid": "PASS", "stress.mid": "FAIL",
            "westminster.mid": "PASS", "westminster-raw.mid": "FAIL"}, f"songs checked as written: {r}")
check((midis / "westminster.mid").read_bytes() != (songs / "westminster.mid").read_bytes(), "fit wrote a new file")
check(c.post("/api/songs").status_code == 405 and c.delete("/api/songs/ode.mid").status_code == 405, "no upload / delete")
check("carillon fit" in c.get("/api/songs/westminster-raw.mid").get_json()["summary"], "unfitted song report says to fit")
check(c.post("/api/queue", json={"song": "westminster-raw.mid"}).status_code == 400, "unfitted song can't be queued")
check(c.get("/api/songs/../../etc/passwd").status_code == 404, "no path escape")
check(c.post("/api/queue", json={"song": "junk.mid"}).status_code == 400, "broken file can't be queued")
check(c.post("/api/queue", json={"song": "stress.mid"}).status_code == 400, "failing song can't be queued")
check(c.post("/api/queue", json={"song": "nope.mid"}).status_code == 404, "unknown song 404")

print("playback timing")
link.strikes.clear()
c.post("/api/queue", json={"song": "short.mid"})
check(wait_for(lambda: len(link.strikes) == 8, 6), "all 8 strikes sent")
ts = [t for t, _, _ in link.strikes]
gaps = [round((b - a) * 1000) for a, b in zip(ts, ts[1:])]
check(all(abs(g - 250) <= 3 for g in gaps), f"strike spacing 250 ms ±3: {gaps}")
check(wait_for(lambda: c.get("/api/status").get_json()["history"], 5), "lands in history")
check(c.get("/api/status").get_json()["history"][0]["result"] == "finished", "result finished")

print("stop / skip / queue management")
c.post("/api/queue", json={"song": "westminster.mid"})
a = c.post("/api/queue", json={"song": "ode.mid"}).get_json()
b = c.post("/api/queue", json={"song": "short.mid"}).get_json()
check(wait_for(lambda: (c.get("/api/status").get_json()["now_playing"] or {}).get("song") == "westminster.mid", 3), "westminster playing")
check(c.delete(f"/api/queue/{b['id']}").get_json()["ok"], "remove queued item")
c.post("/api/skip")
check(wait_for(lambda: (c.get("/api/status").get_json()["now_playing"] or {}).get("song") == "ode.mid", 3), "skip moves to next")
c.post("/api/stop")
check(wait_for(lambda: c.get("/api/status").get_json()["now_playing"] is None, 3), "stop ends playback")
s = c.get("/api/status").get_json()
check(s["queue"] == [] and [h["result"] for h in s["history"][:2]] == ["stopped", "stopped"], "queue cleared, both marked stopped")
n = len(link.strikes); time.sleep(0.6)
check(len(link.strikes) == n, "no strikes after stop")

print("schedules")
soon = (datetime.now() + timedelta(seconds=2)).isoformat(timespec="seconds")
check(c.post("/api/schedules", json={"song": "short.mid", "at": soon}).status_code == 200, "add one-off")
past = (datetime.now() - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
check(c.post("/api/schedules", json={"song": "short.mid", "at": past}).status_code == 400, "past one-off refused")
d = c.post("/api/schedules", json={"song": "short.mid", "at": past, "repeat": "daily"}).get_json()
sch = {x["id"]: x for x in c.get("/api/schedules").get_json()}
check(sch[d["id"]]["next_at"] > time.time() + 22 * 3600, "past daily rolls to tomorrow")
check(wait_for(lambda: any(h.get("source") == "schedule" for h in c.get("/api/status").get_json()["history"])
               or (c.get("/api/status").get_json()["now_playing"] or {}).get("source") == "schedule", 8), "one-off fires and plays")
check(len(c.get("/api/schedules").get_json()) == 1, "one-off removed after firing; daily remains")
c.delete(f"/api/schedules/{d['id']}")
paused = Station(tmp / "data2", FakeLink(), check_clock=lambda: False)
paused.song_path  # noqa
(tmp / "data2" / "songs" / "short.mid").write_bytes((midis / "short.mid").read_bytes())
paused.add_schedule("short.mid", (datetime.now() + timedelta(seconds=1)).isoformat(timespec="seconds"))
time.sleep(2.5)
check(paused.player.status()["now_playing"] is None and len(paused.schedules()) == 1, "unsynced clock: schedule waits")

print("tower test flow")
wait_for(lambda: c.get("/api/status").get_json()["now_playing"] is None, 5)
link.strikes.clear()
st.player.speed = 40.0   # don't sit through 2.5 minutes (fake firmware will log re-arm DROPs at this speed: expected)
r = c.post("/api/test/start", json={"lead_in_s": 0}).get_json()
check(r["kind"] == "test", "test sequence queued")
check(wait_for(lambda: c.get("/api/status").get_json()["now_playing"] is None and len(link.strikes) > 100, 15), "test sequence played")
pulses = sorted({p for _, _, p in link.strikes})
check(1 in pulses and 40 in pulses, f"test strikes carry their own pulse lengths ({pulses[:4]}…)")
st.player.speed = 1.0
manifest = json.loads(st.testseq_path.read_text())
rec = tmp / "phone.wav"
sim.render(manifest, sim.make_tower(), rec)
aid = c.post("/api/test/upload", data={"file": (open(rec, "rb"), "Voice Memo 12.wav")},
             content_type="multipart/form-data").get_json()["id"]
check(wait_for(lambda: c.get(f"/api/test/{aid}").get_json()["state"] != "running", 60), "analysis finishes")
a = c.get(f"/api/test/{aid}").get_json()
check(a["state"] == "done" and "wire 5 dead" in a["report"], "report finds the dead wire")
check(c.post(f"/api/test/{aid}/adopt").get_json().get("ok"), "adopt profile")
p = c.get("/api/status").get_json()["profile"]
check(not p["assumed"] and p["pulse_ms"] == 14.0, "measured profile in use")
check(link.pulse[0] == 14 and link.rearm[0] == 130 and link.map.get(55) == 1 and 59 not in link.map,
      "teensy got measured pulse/re-arm and a map without the dead wire")
after = {x["name"]: x["status"] for x in c.get("/api/songs").get_json()}
print("    statuses under the measured profile:", after)
check(after["short.mid"] == "WARN" and after["ode.mid"] == "WARN" and after["westminster.mid"] == "PASS",
      "songs re-checked (not changed) against the new profile: weak notes now flagged")

print("test results view")
tests = c.get("/api/tests").get_json()
check(len(tests) == 1 and tests[0]["current"], "test listed and marked in use")
d = c.get(f"/api/tests/{tests[0]['name']}").get_json()
check(d["counts"]["dead"] == 1 and d["previous"] is None and len(d["wires"]) == 25, "structured results")
check(d["pulse"]["dynamics_db"] < 3 and d["report_text"], "pulse dynamics + text report included")
check(not any(r["flag"] for r in d["roughness"] if r["name"] == "octave"), "octave not flagged")
t2 = sim.make_tower(); t2["dead"] = [5, 7]
sim.render(manifest, t2, rec, seed=5)
time.sleep(1.1)
aid2 = c.post("/api/test/upload", data={"file": (open(rec, "rb"), "second.wav")},
              content_type="multipart/form-data").get_json()["id"]
wait_for(lambda: c.get(f"/api/test/{aid2}").get_json()["state"] != "running", 60)
tests = c.get("/api/tests").get_json()
d2 = c.get(f"/api/tests/{tests[0]['name']}").get_json()
check(not d2["current"] and d2["previous"] == tests[1]["name"], "new test not in use until adopted")
check(any("Wire 7" in x and "dead" in x for x in d2["changes"]), f"change vs previous reported: {d2['changes']}")
check(c.post(f"/api/tests/{tests[0]['name']}/adopt").get_json().get("ok"), "adopt by name")
check(c.get("/api/tests").get_json()[0]["current"], "now in use")
check(c.get("/api/tests/nope").status_code == 404, "unknown test 404")

print("soundbank + preview")
import zipfile
r = c.get("/api/songs/short.mid/preview.wav")
check(r.status_code == 200 and r.data[:4] == b"RIFF" and len(r.data) > 100_000, "song preview renders")
check(c.get("/api/songs/stress.mid/preview.wav").status_code == 400, "failing song has no preview")
r = c.get(f"/api/soundbank/{tests[0]['name']}.sf2")
check(r.status_code == 200 and r.data[8:12] == b"sfbk", "test's SoundFont downloads")
r = c.get("/api/soundbank/current.sfz.zip")
names = zipfile.ZipFile(io.BytesIO(r.data)).namelist()
check(r.status_code == 200 and len([n for n in names if n.endswith(".wav")]) == 23,
      f"SFZ zip has one sample per playable wire ({len(names) - 1} samples; 2 wires dead)")

print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

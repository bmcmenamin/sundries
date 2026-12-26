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
from carillon.station import Station, freshest_first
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
st = Station(tmp / "data", link, check_clock=lambda: True, base_midi=55)   # sim tower: wire 1 = G3
app = create_app(st)
c = app.test_client()

print("status / teensy config")
s = c.get("/api/status").get_json()
check(s["teensy"]["connected"] and s["profile"]["assumed"], "status shows fake teensy + assumed profile")
check(wait_for(lambda: link.rearm[0] == 250 and 55 in link.map, 5), "profile pushed to teensy on connect")
check(c.get("/").status_code == 200 and b"Dong-Tower" in c.get("/").data, "control page served")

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
check(wait_for(lambda: (c.get("/api/status").get_json()["now_playing"] or {}).get("song") == "westminster.mid", 8), "westminster playing")
check(c.delete(f"/api/queue/{b['id']}").get_json()["ok"], "remove queued item")
c.post("/api/skip")
check(wait_for(lambda: (c.get("/api/status").get_json()["now_playing"] or {}).get("song") == "ode.mid", 8), "skip moves to next")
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
check(wait_for(lambda: any(h.get("source") == "schedule" for h in c.get("/api/status").get_json()["history"])
               or (c.get("/api/status").get_json()["now_playing"] or {}).get("source") == "schedule", 8), "one-off fires and plays")
check(c.get("/api/schedules").get_json() == [], "one-off removed after firing")
paused = Station(tmp / "data2", FakeLink(), check_clock=lambda: False)
paused.song_path  # noqa
(tmp / "data2" / "songs" / "short.mid").write_bytes((midis / "short.mid").read_bytes())
paused.add_schedule("short.mid", (datetime.now() + timedelta(seconds=1)).isoformat(timespec="seconds"))
time.sleep(2.5)
check(paused.player.status()["now_playing"] is None and len(paused.schedules()) == 1, "unsynced clock: schedule waits")

print("gap between items; scheduled songs jump the queue")
c.post("/api/queue", json={"song": "westminster.mid"})
c.post("/api/queue", json={"song": "ode.mid"})
check(wait_for(lambda: (c.get("/api/status").get_json()["now_playing"] or {}).get("song") == "westminster.mid", 8), "first playing")
st.player.enqueue_scheduled(st.song_item("short.mid", source="schedule"))
st.player.enqueue_scheduled(st.song_item("westminster.mid", source="schedule"))
check([q["song"] for q in st.player.status()["queue"]] == ["short.mid", "westminster.mid", "ode.mid"],
      "scheduled go next, in firing order; the rest follows")
check(st.player.status()["now_playing"]["song"] == "westminster.mid", "current song isn't interrupted")
c.post("/api/skip")
check(wait_for(lambda: st.player.status()["now_playing"] is None, 2), "skipped")
ended = time.monotonic()
check(wait_for(lambda: st.player.status()["now_playing"], 8), "next one starts")
check(time.monotonic() - ended > 3.0, "after a pause")
c.post("/api/stop")
wait_for(lambda: st.player.status()["now_playing"] is None, 3)

print("tower test flow")
wait_for(lambda: c.get("/api/status").get_json()["now_playing"] is None, 5)
link.strikes.clear()
st.player.speed = 40.0   # don't sit through 2.5 minutes (fake firmware will log re-arm DROPs at this speed: expected)
r = c.post("/api/test/start", json={"lead_in_s": 0}).get_json()
check(r["kind"] == "test", "test sequence queued")
check(wait_for(lambda: c.get("/api/status").get_json()["now_playing"] is None and len(link.strikes) >= 90, 15), "test sequence played")
pulses = sorted({p for _, _, p in link.strikes})
check(pulses == [20, 40] and len(link.strikes) >= 90, f"four scales + sync + re-arm pairs ({len(link.strikes)} strikes)")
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
check(not p["assumed"] and p["pulse_ms"] == 40.0, "measured profile in use")
check(link.pulse[0] == 40 and link.rearm[0] == int(st.profile().rearm_ms) != 250 and link.map.get(55) == 1 and 59 not in link.map,
      "teensy got measured pulse/re-arm and a map without the dead wire")
after = {x["name"]: x["status"] for x in c.get("/api/songs").get_json()}
print("    statuses under the measured profile:", after)
flagged = [n for n in ("short.mid", "ode.mid", "westminster.mid") if after[n] != "PASS"]
check(len(flagged) >= 2 and after["short.mid"] == "WARN",
      f"songs re-checked (not changed) against the new profile: weak or dead notes now flagged: {flagged}")

print("test results view")
tests = c.get("/api/tests").get_json()
check(len(tests) == 1 and tests[0]["current"], "test listed and marked in use")
d = c.get(f"/api/tests/{tests[0]['name']}").get_json()
check(d["counts"]["dead"] == 1 and d["previous"] is None and len(d["wires"]) == 25, f"structured results {d['counts']}")
check(not d["pulse"]["swept"] and d["report_text"], "no sweeps, text report included")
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

print("library")
found = c.get("/api/library/search?q=westminster").get_json()
listed = {x["name"]: x["status"] for x in c.get("/api/songs").get_json()}
check({f["filename"]: f["status"] for f in found} == {n: listed[n] for n in ("westminster-raw.mid", "westminster.mid")},
      "search finds songs, each checked against the tower")
check(c.get("/api/library/search?q=ode+beethoven").get_json() == [] and len(c.get("/api/library").get_json()) >= 5,
      "no match -> empty; library lists the folder")
(songs / "ZED__TEST_SONG__1.mid").write_bytes((songs / "short.mid").read_bytes())
uploaded = tmp / "data" / "uploaded"
(uploaded / "ZED__RAW_SONG__1.mid").write_bytes((midis / "ode.mid").read_bytes())
(uploaded / "broken.mid").write_bytes(b"not midi")
check(c.post("/api/library/refresh").status_code == 202, "refresh starts in the background")
check(wait_for(lambda: c.get("/api/library/refresh").get_json()["state"] == "done", 60), "refresh finishes")
job = c.get("/api/library/refresh").get_json()
by_source = {r["source"]: r["status"] for r in job["results"]}
check(by_source.get("ZED__RAW_SONG__1.mid") in ("PASS", "WARN") and by_source.get("broken.mid") == "ERROR",
      f"raw file ingested, broken one reported: {by_source}")
check((songs / "ZED__RAW_SONG__1.auto-arranged.mid").exists() and not (songs / "broken.auto-arranged.mid").exists(), "playable copy written only for the good one")
check(job["added"] == 2 and any(r["label"] == "Zed – Raw Song" for r in c.get("/api/library").get_json()),
      "new files are in the library")
c.post("/api/library/refresh")
check(wait_for(lambda: c.get("/api/library/refresh").get_json()["state"] == "done", 60)
      and [r["source"] for r in c.get("/api/library/refresh").get_json()["results"]] == ["broken.mid"],
      "a second refresh skips what already has a playable copy")
r = c.put("/api/library/ZED__TEST_SONG__1.mid", json={"artist": "Zed", "title": "Test Song", "version": 1,
                                                      "filename": "zed-test.mid"})
check(r.status_code == 200 and (songs / "zed-test.mid").exists(), "edit + rename through the API")
check(c.put("/api/library/zed-test.mid", json={"title": "", "filename": "zed-test.mid"}).status_code == 400, "bad edit refused")
check(c.put("/api/library/nope.mid", json={"title": "x", "filename": "nope.mid"}).status_code == 404, "unknown song 404")
check(c.post("/api/queue", json={"song": "zed-test.mid"}).status_code == 200
      and wait_for(lambda: (c.get("/api/status").get_json()["now_playing"] or {}).get("title") == "Zed – Test Song", 8),
      "playing shows the song's name, not its file name")
c.post("/api/stop")
check(c.get("/library").status_code == 200 and b"Library" in c.get("/library").data, "library page served")
wait_for(lambda: c.get("/api/status").get_json()["now_playing"] is None, 3)

print("random song")
check(freshest_first(["a", "b", "c"], ["a", "b", "a"]) == ["c", "b", "a"], "unheard first, then longest ago")
check(sorted(freshest_first(["a", "b"], [])) == ["a", "b"] and freshest_first([], ["a"]) == [], "no history / no songs")
rs = Station(tmp / "data4", FakeLink(), check_clock=lambda: True)
rc = create_app(rs).test_client()
rand = lambda: rc.post("/api/queue/random", json={"source": "phone"})
check(rand().status_code == 404, "empty folder: 404")
for n in ("short.mid", "ode.mid", "stress.mid", "junk.mid"):
    shutil.copy(songs / n, tmp / "data4" / "songs" / n)
picks = [rand().get_json() for _ in range(2)]
check(sorted(p["song"] for p in picks) == ["ode.mid", "short.mid"] and picks[0]["source"] == "phone",
      "only playable songs, no repeat while another is unheard")
check(rand().get_json()["song"] == picks[0]["song"], "2 playable of 4 files: only the last one is avoided")
check([rs.playable(n) for n in ("ode.mid", "stress.mid", "junk.mid", "gone.mid")] == [True, False, False, False],
      "playable: passes the check and can be read")
rs.player.stop()
quiet = Station(tmp / "data5", FakeLink(), check_clock=lambda: True).player
quiet.history.extend([{"song": "yesterday.mid", "ended_at": time.time() - 25 * 3600},
                      *({"song": f"{i}.mid", "ended_at": time.time()} for i in range(21))])
check(quiet.recent_songs() == [f"{i}.mid" for i in range(20, 0, -1)],
      "avoided: the last 20 songs, none older than a day")
quiet.history.clear()
quiet.history.extend({"song": s, "ended_at": time.time()} for s in ("a", "b", "c", "b", "b"))   # oldest first
check(quiet.recent_songs(2) == ["b", "c"] and quiet.recent_songs(0) == [], "a repeat takes only one place")
quiet.history.clear()
quiet.history.append({"song": "yesterday.mid", "ended_at": time.time() - 25 * 3600})
check(quiet.recent_songs() == [], "a day-old play is fair game again")

print("pulse test strike")
n = len(link.strikes)
check(c.post("/api/test/strike", json={"wire": 13, "pulse_ms": 60}).status_code == 200 and len(link.strikes) == n + 1,
      "single test strike sent")
check(c.post("/api/test/strike", json={"wire": 26, "pulse_ms": 60}).status_code == 400
      and c.post("/api/test/strike", json={"wire": 1, "pulse_ms": 500}).status_code == 400, "out-of-range refused")

print("per-note debug buttons")
dn = c.get("/api/debug/notes").get_json()
check(len(dn["notes"]) == 25 and dn["notes"][0]["wire"] == 1, "notes listed by pitch")
c.post("/api/test/strike", json={"wire": 20, "pulse_ms": 40})
check(link.strikes[-1][1] == 20, "wire 20 fires wire 20")

print("pin bench")


class BenchFake(FakeLink):
    """Answers like firmware/bench: pins 0-2 only, holds whatever is set."""
    PINS = (0, 1, 2)

    def __init__(self):
        super().__init__()
        self.version = "bench"
        self.held = set()

    def command(self, line, timeout=1.0):
        t = line.split()
        if t[0] == "STATE":
            return [f"OK bench pins {','.join(map(str, self.PINS))} on {','.join(map(str, sorted(self.held))) or '-'}"]
        if t[0] == "SET" and int(t[1]) in self.PINS:
            (self.held.add if t[2] == "1" else self.held.discard)(int(t[1]))
            return ["OK set"]
        if t[0] in ("ALL", "OFF"):
            self.held = set(self.PINS) if t[0] == "ALL" else set()
            return ["OK"]
        return ["ERR unknown command"]


check(c.get("/api/bench").status_code == 409, "normal firmware: no bench")
bench_link = BenchFake()
bc = create_app(Station(tmp / "data3", bench_link, check_clock=lambda: True)).test_client()
on = lambda r: [p["pin"] for p in r.get_json()["pins"] if p["on"]]
check([p["pin"] for p in bc.get("/api/bench").get_json()["pins"]] == [0, 1, 2], "bench lists the firmware's pins")
check(on(bc.post("/api/bench", json={"pin": 1, "on": True})) == [1], "pin on")
check(on(bc.post("/api/bench", json={"pin": 2, "on": True})) == [1, 2], "pins hold independently")
check(on(bc.post("/api/bench", json={"pin": 1, "on": False})) == [2], "pin off")
check(on(bc.post("/api/bench", json={"all": True})) == [0, 1, 2], "all on")
check(on(bc.post("/api/bench", json={"all": False})) == [], "all off")
check(bc.post("/api/bench", json={"pin": 9, "on": True}).status_code == 400, "pin the firmware doesn't have is refused")
check(bc.post("/api/bench", json={"on": True}).status_code == 400, "malformed request is refused")

print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

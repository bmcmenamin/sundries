"""Everything the Pi keeps track of: songs, profiles, test runs, schedules.

Data directory layout
  songs/        .mid / .kar files, put there by hand and played exactly as written. Each is
                checked (never changed) against the current profile; ones that fail need
                `carillon fit` -- including after a new profile if a wire they use died.
  profiles/     every profile ever built from a test recording; current.json is the one in use
  recordings/   uploaded test recordings
  testseq.json  the fixed test sequence (written once, never changes)
  schedule.db   SQLite schedules
"""
from __future__ import annotations

import itertools
import json
import logging
import random
import shutil
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import ingest, testseq
from .library import Library
from .player import NO_REPEAT_SONGS, Item, Player
from .profile import Profile, default_profile, note_name
from .teensy import LinkBase
from . import validate as V

log = logging.getLogger("carillon.station")
SONG_EXT = {".mid", ".midi", ".kar"}
MISSED_GRACE_S = 600   # a schedule more than 10 min overdue (Pi was off) is skipped, not played late


def clock_synced() -> bool | None:
    """True/False from systemd; None if we can't tell (not a systemd box)."""
    try:
        out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                             capture_output=True, text=True, timeout=2)
        if out.returncode == 0 and out.stdout.strip() in ("yes", "no"):
            return out.stdout.strip() == "yes"
    except Exception:
        pass
    return None


def freshest_first(names: list[str], recent: list[str]) -> list[str]:
    """names with never-recent ones first (random order), then from longest ago to newest.
    recent is newest first and may repeat."""
    age = {name: i for i, name in reversed(list(enumerate(recent)))}   # newest mention wins
    return sorted(random.sample(names, len(names)), key=lambda n: -age.get(n, len(recent)))


class Station:
    def __init__(self, data_dir: str | Path, link: LinkBase, speed: float = 1.0,
                 check_clock=clock_synced, base_midi: int | None = None):
        self.dir = Path(data_dir)
        for d in ("songs", "uploaded", "profiles", "recordings"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        self.link = link
        self.player = Player(link, speed)
        self.check_clock = check_clock
        self.base_midi = base_midi   # pitch of wire 1 if known: the tower test measures each wire at its expected note
        self.testseq_path = self.dir / "testseq.json"
        if not testseq.is_current(self.testseq_path):
            testseq.save(self.testseq_path)
        self._vcache: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self.analyses: dict[int, dict] = {}
        self._aid = itertools.count(1)
        self._db_init()
        self.library = Library(self.dir / "schedule.db", self.dir / "songs")
        self._ingest_lock = threading.Lock()
        self._ingest = {"state": "idle"}
        self._pushed_for = None
        threading.Thread(target=self._scheduler, daemon=True, name="scheduler").start()
        threading.Thread(target=self._keep_teensy_configured, daemon=True, name="teensy-config").start()

    def debug_notes(self) -> dict:
        """Every note by pitch, for the per-note strike buttons."""
        prof = self.profile()
        return {"notes": sorted(({"wire": n.wire, "note": note_name(n.midi) if n.midi is not None else f"wire {n.wire}",
                                  "midi": n.midi, "status": n.status}
                                 for n in prof.notes), key=lambda d: (d["midi"] is None, d["midi"] or d["wire"]))}

    # ================================================================ profile
    @property
    def profile_path(self) -> Path:
        return self.dir / "profiles" / "current.json"

    def profile(self) -> Profile:
        if self.profile_path.exists():
            return Profile.load(self.profile_path)
        return default_profile(55 if self.base_midi is None else self.base_midi)

    def _profile_stamp(self):
        return self.profile_path.stat().st_mtime if self.profile_path.exists() else 0

    def adopt_profile(self, path: Path) -> None:
        shutil.copy(path, self.profile_path)
        self._vcache.clear()
        self.push_profile()

    def push_profile(self) -> list[str]:
        out = self.link.push_profile(self.profile())
        self._pushed_for = (self.link.version, self._profile_stamp())
        return out

    def _keep_teensy_configured(self):
        """After (re)connect, make sure the board holds the current profile's settings."""
        while True:
            time.sleep(2)
            if self.link.connected and self._pushed_for != (self.link.version, self._profile_stamp()):
                try:
                    self.push_profile()
                    log.info("pushed profile to teensy")
                except Exception as e:
                    log.warning("profile push failed: %s", e)

    def profile_summary(self) -> dict:
        p = self.profile()
        playable = [n for n in p.notes if n.midi is not None and n.status != "dead"]
        return {
            "assumed": p.assumed, "source": p.source, "created": p.extra.get("created"),
            "range": f"{note_name(min(n.midi for n in playable))}–{note_name(max(n.midi for n in playable))}" if playable else None,
            "problems": [{"wire": n.wire, "note": note_name(n.midi), "status": n.status, "detail": "; ".join(n.notes)}
                         for n in p.notes if n.status != "ok"],
            "pulse_ms": p.pulse_ms, "rearm_ms": p.rearm_ms,
        }

    # ================================================================ songs
    def song_path(self, name: str) -> Path:
        p = (self.dir / "songs" / name).resolve()
        if p.parent != (self.dir / "songs").resolve() or p.suffix.lower() not in SONG_EXT:
            raise FileNotFoundError(name)
        return p

    def check_song(self, name: str) -> V.Result:
        path = self.song_path(name)
        key = (path.stat().st_mtime, self._profile_stamp())
        hit = self._vcache.get(name)
        if hit and hit[0] == key:
            return hit[1]
        r = V.validate(path, self.profile())
        self._vcache[name] = (key, r)
        return r

    def songs(self) -> list[dict]:
        out = []
        for p in sorted((self.dir / "songs").iterdir(), key=lambda p: p.name.lower()):
            if p.suffix.lower() not in SONG_EXT:
                continue
            try:
                r = self.check_song(p.name)
                out.append({"name": p.name, "status": r.status, "duration_s": round(r.duration_s, 1),
                            "strikes": len(r.strikes)})
            except Exception as e:
                out.append({"name": p.name, "status": "ERROR", "error": str(e)})
        return out

    def song_report(self, name: str) -> dict:
        r = self.check_song(name)
        return {"name": name, "status": r.status, "duration_s": round(r.duration_s, 1),
                "strikes": len(r.strikes),
                "summary": V.summary(r, name, max_lines=200)}

    def playable(self, name: str) -> bool:
        try:
            r = self.check_song(name)
        except Exception:                          # gone or unreadable
            return False
        return r.status != "FAIL" and bool(r.strikes)

    def song_item(self, name: str, source: str = "web") -> Item:
        self.song_path(name)                       # FileNotFoundError for unknown names
        try:
            r = self.check_song(name)
        except FileNotFoundError:
            raise
        except Exception as e:                     # unreadable MIDI
            raise ValueError(f"{name} can't be read: {e}")
        if r.status == "FAIL" or not r.strikes:
            raise ValueError(f"{name} can't be played as written -- run `carillon fit` on it")
        return Item(title=self.library.label(name), strikes=V.strike_list(r, self.profile()),
                    source=source, song=name)

    def queue_random(self, source: str = "web") -> Item:
        """Queue a playable song, preferring ones not queued or played lately. LookupError if none."""
        with self._lock:            # two requests at once must not both pick the same song
            names = [row["filename"] for row in self.library.rows()]
            # only need to know the playable count up to the point where it stops mattering
            playable = sum(1 for _ in itertools.islice(filter(self.playable, names), 2 * NO_REPEAT_SONGS))
            avoid = self.player.recent_songs(min(NO_REPEAT_SONGS, playable // 2))
            for name in freshest_first(names, avoid):
                try:                # checked one at a time, so a big library isn't validated up front
                    return self.player.enqueue(self.song_item(name, source))
                except (ValueError, FileNotFoundError):
                    continue
        raise LookupError("no playable songs")

    # ================================================================ library
    def search_songs(self, query: str, limit: int = 20) -> list[dict]:
        """Library matches, each checked against the tower (cached) so the page can grey out the unplayable."""
        def checked(row: dict) -> dict:
            try:
                r = self.check_song(row["filename"])
            except Exception:
                return {**row, "status": "ERROR", "duration_s": None}
            return {**row, "status": r.status, "duration_s": round(r.duration_s, 1)}

        return [checked(row) for row in self.library.search(query, limit)]

    def start_ingest(self) -> dict:
        """Process every new file in uploaded/ in the background, then rescan the songs folder."""
        with self._ingest_lock:
            if self._ingest["state"] != "running":
                self._ingest = {"state": "running", "total": 0, "done": 0, "current": None, "results": []}
                threading.Thread(target=self._run_ingest, daemon=True, name="ingest").start()
        return self.ingest_status()

    def ingest_status(self) -> dict:
        with self._ingest_lock:
            return {**self._ingest, "results": list(self._ingest.get("results", []))}

    def _run_ingest(self) -> None:
        songs, profile = self.dir / "songs", self.profile()
        try:
            todo = ingest.pending(self.dir / "uploaded", songs)
            self._ingest.update(total=len(todo), assumed=profile.assumed)
            for i, source in enumerate(todo):
                self._ingest.update(done=i, current=source.name)
                result = ingest.ingest_one(source, songs, profile)
                self._ingest["results"] = [*self._ingest["results"], result.to_json()]
            added, removed = self.library.scan()
            self._ingest.update(state="done", done=len(todo), current=None, added=added, removed=removed)
        except Exception as e:
            log.exception("ingest failed")
            self._ingest.update(state="failed", error=str(e), current=None)

    def update_song(self, filename: str, artist: str, title: str, version: int | None, new_filename: str) -> None:
        self.song_path(filename)                       # FileNotFoundError for unknown names
        if new_filename != filename:
            self.song_path(new_filename)               # same folder, allowed extension
        self.library.update(filename, artist, title, version, new_filename)
        self._vcache.pop(filename, None)

    # ================================================================ tower test
    def test_item(self, lead_in_s: float = 10.0) -> Item:
        m = json.loads(self.testseq_path.read_text())
        strikes = [{"t": e["t"], "wire": e["wire"], "pulse_ms": e["pulse_ms"]} for e in m["events"]]
        return Item(title="Tower test sequence", strikes=strikes, source="test", kind="test",
                    lead_in_s=lead_in_s)

    def start_analysis(self, filename: str, data: bytes) -> int:
        from werkzeug.utils import secure_filename
        aid = next(self._aid)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        rec = self.dir / "recordings" / f"{stamp}-{secure_filename(filename) or 'recording'}"
        rec.write_bytes(data)
        out = self.dir / "profiles" / f"profile-{stamp}.json"
        self.analyses[aid] = {"id": aid, "state": "running", "recording": rec.name, "started": time.time()}

        def work():
            from .analyze import analyze
            try:
                _, report = analyze(rec, self.testseq_path, out, self.base_midi)
                out.with_suffix(".txt").write_text(report)
                self.analyses[aid].update(state="done", report=report, profile=out.name)
            except Exception as e:
                log.exception("analysis failed")
                self.analyses[aid].update(state="failed", error=str(e))
        threading.Thread(target=work, daemon=True, name=f"analysis-{aid}").start()
        return aid

    # ================================================================ test results
    def _test_files(self) -> list[Path]:
        return sorted((self.dir / "profiles").glob("profile-*.json"), reverse=True)  # newest first

    def _is_current(self, path: Path) -> bool:
        return self.profile_path.exists() and path.read_bytes() == self.profile_path.read_bytes()

    def list_tests(self) -> list[dict]:
        out = []
        for f in self._test_files():
            try:
                p = Profile.load(f)
            except Exception:
                continue
            counts = {}
            for n in p.notes:
                counts[n.status] = counts.get(n.status, 0) + 1
            out.append({"name": f.stem, "created": p.extra.get("created"), "recording": p.source,
                        "current": self._is_current(f), "counts": counts})
        return out

    def test_detail(self, name: str) -> dict:
        files = self._test_files()
        path = self.dir / "profiles" / f"{Path(name).stem}.json"
        if path not in files:
            raise FileNotFoundError(name)
        p = Profile.load(path)
        ex = p.extra
        wires = [{"wire": n.wire, "note": note_name(n.midi) if n.midi is not None else None,
                  "status": n.status, "cents": n.cents, "latency_ms": n.latency_ms,
                  "level_db": n.level_db, "t60_s": n.t60_s, "hits": n.hits, "notes": n.notes}
                 for n in p.notes]
        counts = {s: sum(1 for w in wires if w["status"] == s)
                  for s in ("ok", "out_of_tune", "unreliable", "dead")}
        playable = [n for n in p.notes if n.midi is not None]

        # does pulse length change loudness? (per wire, relative to its longest pulse)
        rel = {}
        rows = ex.get("pulse_sweep", {}).get("rows", [])
        for w in {r["wire"] for r in rows}:
            heard = [r for r in rows if r["wire"] == w and r["heard"]]
            if heard:
                ref = max(heard, key=lambda r: r["pulse_ms"])["level_db"]
                for r in heard:
                    rel.setdefault(r["pulse_ms"], []).append(r["level_db"] - ref)
        means = {k: sum(v) / len(v) for k, v in rel.items()}
        dyn = round(max(means.values()) - min(means.values()), 1) if len(means) > 2 else None

        from . import roughness as R
        good = [n for n in p.notes if n.status == "ok" and n.freq_hz]
        rough = []
        for k, v in R.by_interval([n.midi for n in good], [n.freq_hz for n in good],
                                  [n.partials for n in good]).items():
            rough.append({"name": v["label"], "semitones": v["semitones"], "tower": v["tower_rel"],
                          "normal": v["ref_rel"], "flag": bool(v["ratio"] > 1.3 and v["tower_rel"] >= 0.8)})

        order = [n.wire for n in sorted(playable, key=lambda n: n.midi)]

        # compare with the test before this one
        changes, prev_name = [], None
        idx = files.index(path)
        if idx + 1 < len(files):
            prev_name = files[idx + 1].stem
            prev = Profile.load(files[idx + 1])
            for a, b in zip(prev.notes, p.notes):
                tag = f"Wire {b.wire} ({note_name(b.midi) if b.midi is not None else note_name(a.midi)})"
                if a.status != b.status:
                    changes.append(f"{tag}: {a.status.replace('_', ' ')} → {b.status.replace('_', ' ')}")
                elif a.cents is not None and b.cents is not None and abs(b.cents - a.cents) >= 8:
                    changes.append(f"{tag}: tuning moved {b.cents - a.cents:+.0f} cents")
                if a.latency_ms is not None and b.latency_ms is not None and abs(b.latency_ms - a.latency_ms) >= 8:
                    changes.append(f"{tag}: timing moved {b.latency_ms - a.latency_ms:+.0f} ms")
            if abs(p.global_cents_offset - prev.global_cents_offset) >= 5:
                changes.append(f"Whole tower tuning moved {p.global_cents_offset - prev.global_cents_offset:+.0f} cents")
            if abs(p.pulse_ms - prev.pulse_ms) >= 1:
                changes.append(f"Recommended pulse {prev.pulse_ms:.0f} → {p.pulse_ms:.0f} ms")
            if abs(p.rearm_ms - prev.rearm_ms) >= 5:
                changes.append(f"Recommended re-arm {prev.rearm_ms:.0f} → {p.rearm_ms:.0f} ms")

        txt = path.with_suffix(".txt")
        return {
            "name": path.stem, "created": ex.get("created"), "recording": p.source,
            "current": self._is_current(path), "tuning_cents": p.global_cents_offset,
            "range": f"{note_name(min(n.midi for n in playable))}–{note_name(max(n.midi for n in playable))}" if playable else None,
            "counts": counts, "wires": wires, "in_order": order == sorted(order),
            "duplicates": ex.get("duplicate_pitches", {}),
            "pulse": {"swept": bool(ex.get("pulse_sweep", {}).get("rows")),
                      "min_reliable_ms": ex.get("pulse_sweep", {}).get("min_reliable_ms"),
                      "recommended_ms": p.pulse_ms, "dynamics_db": dyn},
            "rearm": {"by_wire": ex.get("rearm_sweep", {}).get("min_gap_ms_by_wire", {}),
                      "swept": bool(ex.get("rearm_sweep", {}).get("rows")),
                      "measured_ms": next((g for g in ex.get("rearm_sweep", {}).get("min_gap_ms_by_wire", {}).values() if g), None),
                      "recommended_ms": p.rearm_ms},
            "roughness": rough,
            "previous": prev_name, "changes": changes,
            "report_text": txt.read_text(errors="replace") if txt.exists() else None,   # a damaged .txt must not hide the results
        }

    def soundbank(self, name: str | None, kind: str = "sf2") -> Path:
        """SoundFont (or zipped SFZ) for a test's profile, or the current profile if name is None."""
        from . import soundbank as sb
        import zipfile, tempfile
        if name is None:
            prof, stamp, base = self.profile(), self._profile_stamp(), "current"
        else:
            path = self.dir / "profiles" / f"{Path(name).stem}.json"
            if path not in self._test_files():
                raise FileNotFoundError(name)
            prof, stamp, base = Profile.load(path), path.stat().st_mtime, path.stem
        cache = self.dir / "cache"
        cache.mkdir(exist_ok=True)
        out = cache / f"{base}-{int(stamp)}.{'sf2' if kind == 'sf2' else 'sfz.zip'}"
        if not out.exists():
            if kind == "sf2":
                sb.write_sf2(prof, out)
            else:
                with tempfile.TemporaryDirectory() as td:
                    sb.write_sfz(prof, td)
                    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                        for f in Path(td).rglob("*"):
                            if f.is_file():
                                z.write(f, Path("dongtower") / f.relative_to(td))
        return out

    def preview(self, song: str) -> bytes:
        """WAV of a song as the tower will play it (current profile), cached."""
        from . import soundbank as sb
        path = self.song_path(song)
        r = self.check_song(song)
        if r.status == "FAIL" or not r.strikes:
            raise ValueError(f"{song} can't be played as written -- run `carillon fit` on it")
        cache = self.dir / "cache"
        cache.mkdir(exist_ok=True)
        out = cache / f"preview-{path.stem}-{int(path.stat().st_mtime)}-{int(self._profile_stamp())}.wav"
        if not out.exists():
            out.write_bytes(sb.wav_bytes(sb.render_strikes([(s.t, s.wire) for s in r.strikes], self.profile())))
        return out.read_bytes()

    def adopt_test(self, name: str) -> None:
        path = self.dir / "profiles" / f"{Path(name).stem}.json"
        if path not in self._test_files():
            raise FileNotFoundError(name)
        self.adopt_profile(path)

    # ================================================================ schedules
    def _db(self):
        c = sqlite3.connect(self.dir / "schedule.db")
        c.row_factory = sqlite3.Row
        return c

    def _db_init(self):
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS schedules (
                id INTEGER PRIMARY KEY, song TEXT NOT NULL,
                next_at REAL NOT NULL,           -- unix time of next run
                repeat TEXT NOT NULL DEFAULT 'once',   -- unused: schedules are one-time
                created REAL NOT NULL, last_result TEXT)""")

    def add_schedule(self, song: str, at_local: str) -> dict:
        """A one-time play at a local wall-clock time such as 2026-12-24T18:00."""
        self.song_path(song)
        when = datetime.fromisoformat(at_local)
        if when.tzinfo is None:
            when = when.astimezone()
        ts = when.timestamp()
        if ts < time.time():
            raise ValueError("that time has already passed")
        with self._db() as c:
            cur = c.execute("INSERT INTO schedules (song, next_at, created) VALUES (?,?,?)",
                            (song, ts, time.time()))
            return {"id": cur.lastrowid}

    def schedules(self) -> list[dict]:
        with self._db() as c:
            rows = c.execute("SELECT * FROM schedules ORDER BY next_at").fetchall()
        return [{**dict(r), "label": self.library.label(r["song"]),
                 "next_local": datetime.fromtimestamp(r["next_at"]).strftime("%a %b %d %H:%M")}
                for r in rows]

    def delete_schedule(self, sid: int) -> None:
        with self._db() as c:
            c.execute("DELETE FROM schedules WHERE id=?", (sid,))

    def _scheduler(self):
        while True:
            time.sleep(1)
            if self.check_clock() is False:      # unknown (None) is treated as fine
                continue
            now = time.time()
            try:
                with self._db() as c:
                    due = c.execute("SELECT * FROM schedules WHERE next_at <= ? ORDER BY next_at", (now,)).fetchall()
                    for r in due:
                        late = now - r["next_at"]
                        if late > MISSED_GRACE_S:
                            result = f"skipped (missed by {late / 60:.0f} min)"
                        else:
                            try:
                                self.player.enqueue_scheduled(self.song_item(r["song"], source="schedule"))
                                result = "queued"
                            except Exception as e:
                                result = f"error: {e}"
                        log.info("schedule %s %s: %s", r["id"], r["song"], result)
                        c.execute("DELETE FROM schedules WHERE id=?", (r["id"],))
            except Exception:
                log.exception("scheduler error")

"""Song metadata: python3 tests/test_library.py"""
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carillon.library import Library, SongMeta

fails = 0


def check(cond, msg):
    global fails
    print(("  ok   " if cond else "  FAIL ") + msg)
    fails += 0 if cond else 1


print("parsing names")
m = SongMeta.from_filename("BRUCE_HORNSBY__THE_WAY_IT_IS__3.mid")
check((m.artist, m.title, m.version) == ("Bruce Hornsby", "The Way It Is", 3), f"artist, title, version: {m}")
m = SongMeta.from_filename("CROSBY_STILLS_NASH_YOUNG__OUR_HOUSE__1.auto-arranged.mid")
check((m.artist, m.title, m.version) == ("Crosby Stills Nash Young", "Our House", 1), ".auto-arranged is ignored")
m = SongMeta.from_filename("MADNESS__OUR_HOUSE.mid")
check((m.artist, m.title, m.version) == ("Madness", "Our House", None), "no version number")
m = SongMeta.from_filename("whatever you like.mid")
check((m.artist, m.title, m.version) == ("", "Whatever You Like", None), "unstructured name is just a title")

print("library")
tmp = Path(tempfile.mkdtemp())
songs = tmp / "songs"
songs.mkdir()
for name in ("MADNESS__OUR_HOUSE__1.mid", "CROSBY_STILLS_NASH_YOUNG__OUR_HOUSE__1.mid",
             "CROSBY_STILLS_NASH_YOUNG__OUR_HOUSE__2.mid", "BRUCE_HORNSBY__THE_WAY_IT_IS__3.mid", "notes.txt"):
    (songs / name).write_bytes(b"x")
with sqlite3.connect(tmp / "schedule.db") as c:
    c.execute("CREATE TABLE schedules (id INTEGER PRIMARY KEY, song TEXT)")
    c.execute("INSERT INTO schedules (song) VALUES ('MADNESS__OUR_HOUSE__1.mid')")

lib = Library(tmp / "schedule.db", songs)
check(len(lib.rows()) == 4, "scanned the folder, ignored non-MIDI files")
names = lambda q: [r["label"] for r in lib.search(q)]
check(names("hornsby") == ["Bruce Hornsby – The Way It Is"], f"search by artist: {names('hornsby')}")
check(names("way it") == ["Bruce Hornsby – The Way It Is"], "search by title")
check(names("is hornsby") == ["Bruce Hornsby – The Way It Is"], "words in any order")
check(names("HOUSE") == ["Crosby Stills Nash Young – Our House (v1)", "Crosby Stills Nash Young – Our House (v2)",
                         "Madness – Our House"], f"version shown only where a song has several: {names('HOUSE')}")
check(names("zzz") == [] and len(lib.search("")) == 4, "no match; empty query lists everything")
check(lib.search("100%") == [] and lib.search("_") == [], "% and _ are plain characters")
check(len(lib.search("", limit=2)) == 2, "limit")

print("changes to the folder")
(songs / "NEW_ARTIST__NEW_SONG__1.mid").write_bytes(b"x")
check("New Artist – New Song" in names("new"), "a new file appears without a manual scan")
(songs / "NEW_ARTIST__NEW_SONG__1.mid").unlink()
check(names("new") == [], "a deleted file disappears")

print("editing")
lib.update("MADNESS__OUR_HOUSE__1.mid", "Madness", "Our House (live)", 1, "MADNESS__OUR_HOUSE__1.mid")
(songs / "MADNESS__OUR_HOUSE__2.mid").write_bytes(b"x")
lib.scan()
check("Madness – Our House (live)" in names("live"), "edited title kept after a rescan")
lib.update("MADNESS__OUR_HOUSE__1.mid", "Madness", "Our House", 1, "madness-our-house.mid")
check((songs / "madness-our-house.mid").exists() and not (songs / "MADNESS__OUR_HOUSE__1.mid").exists(), "file renamed on disk")
check(any(r["filename"] == "madness-our-house.mid" and r["artist"] == "Madness" for r in lib.rows()), "...and in the database, edits kept")
with sqlite3.connect(tmp / "schedule.db") as c:
    check(c.execute("SELECT song FROM schedules").fetchone()[0] == "madness-our-house.mid", "schedules follow the rename")
for bad, why in (("../x.mid", "folder"), ("x.txt", "extension"), ("MADNESS__OUR_HOUSE__2.mid", "existing file")):
    try:
        lib.update("madness-our-house.mid", "Madness", "Our House", 1, bad)
        check(False, f"rename refused: {why}")
    except ValueError:
        check(True, f"rename refused: {why}")
try:
    lib.update("madness-our-house.mid", "Madness", " ", 1, "madness-our-house.mid")
    check(False, "empty title refused")
except ValueError:
    check(True, "empty title refused")

print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

"""Steps for save_test.sh, run inside the pretend Pi:  save_test.py fill|locked|scribble|check"""
import sqlite3
import sys
import time
from pathlib import Path

HOME = Path.home()
DATA = HOME / "carillon-data"
CODE = HOME / "carillon"


def db():
    return sqlite3.connect(DATA / "schedule.db")


def serve():
    """Read schedule.db every second, as the server's scheduler does."""
    sys.path.insert(0, str(CODE))
    from library import open_db
    while True:
        time.sleep(1)
        if (DATA / "schedule.db").exists():
            with open_db(DATA / "schedule.db") as c:
                c.execute("SELECT count(*) FROM sqlite_master").fetchall()


def fill():
    for d in ("songs", "uploaded", "profiles", "recordings"):
        (DATA / d).mkdir(parents=True)
    for f in ("songs/a.mid", "songs/b.mid", "uploaded/a.mid", "recordings/r.webm"):
        (DATA / f).write_text(f)
    for name, body in (("profile-1", "old"), ("profile-2", "used"), ("profile-3", "newer, not used")):
        (DATA / f"profiles/{name}.json").write_text(body)
        (DATA / f"profiles/{name}.txt").write_text(body)
    (DATA / "profiles/current.json").write_text("used")
    (DATA / "settings.json").write_text("{}")
    with db() as c:
        c.execute("CREATE TABLE schedules (id INTEGER PRIMARY KEY, song TEXT)")
        c.execute("CREATE TABLE songs (filename TEXT, artist TEXT)")
        c.execute("INSERT INTO schedules (song) VALUES ('a.mid')")
        c.execute("INSERT INTO songs VALUES ('a.mid', 'edited by hand')")
    (CODE / "new_code.py").write_text("deployed")


def locked():
    try:
        (Path("/media/root-ro") / HOME.relative_to("/") / "x").write_text("x")
    except OSError as e:
        assert e.errno == 30, e       # read-only file system
    else:
        raise AssertionError("the card is still writable")
    assert db().execute("SELECT count(*) FROM schedules").fetchone() == (1,), "saving must not touch the live schedule"


def scribble():
    (DATA / "songs/a.mid").write_text("unsaved change")
    (DATA / "songs/unsaved.mid").write_text("x")


def check():
    names = {str(p.relative_to(DATA)) for p in DATA.rglob("*") if p.is_file()}
    assert names == {"songs/a.mid", "songs/b.mid", "uploaded/a.mid", "settings.json", "schedule.db",
                     "profiles/current.json", "profiles/profile-2.json", "profiles/profile-2.txt"}, names
    assert (DATA / "songs/a.mid").read_text() == "songs/a.mid"
    assert (CODE / "new_code.py").read_text() == "deployed"
    assert (DATA / "songs/a.mid").owner() == "dong"
    assert db().execute("SELECT artist FROM songs").fetchall() == [("edited by hand",)]
    # locked() counts this one again after the next save
    with db() as c:
        assert c.execute("SELECT count(*) FROM schedules").fetchone() == (0,)
        c.execute("INSERT INTO schedules (song) VALUES ('a.mid')")


{"serve": serve, "fill": fill, "locked": locked, "scribble": scribble, "check": check}[sys.argv[1]]()
print("ok:", sys.argv[1])

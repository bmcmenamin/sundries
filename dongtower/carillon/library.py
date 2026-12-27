"""Who sang what: artist, title and version for every song file, in SQLite.

Files in the songs folder are named ARTIST__TITLE__N.mid (an ".auto-arranged" before the
extension is ignored). A new file's metadata is read from its name when the folder is
scanned; after that the database is the truth, so edits made in the library page
survive later scans. Renaming a file from the library page renames it on disk.
"""
from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

SONG_EXT = {".mid", ".midi", ".kar"}
NAMED = re.compile(r"(?P<artist>.+?)__(?P<title>.+?)(?:__(?P<version>\d+))?")


@contextmanager
def open_db(path: Path) -> Iterator[sqlite3.Connection]:
    """Commit and close at the end of the block. sqlite3's own `with` only commits, and a
    database left open stops pi/save.sh from making the card read-only again."""
    with closing(sqlite3.connect(path)) as c, c:
        c.row_factory = sqlite3.Row
        yield c


def pretty(slug: str) -> str:
    return " ".join(slug.replace("_", " ").split()).title()


@dataclass(frozen=True)
class SongMeta:
    filename: str
    artist: str
    title: str
    version: int | None

    @classmethod
    def from_filename(cls, filename: str) -> SongMeta:
        stem = Path(filename).stem.removesuffix(".auto-arranged").removesuffix(".tower")   # .tower: the old name
        named = NAMED.fullmatch(stem)
        if not named:
            return cls(filename, "", pretty(stem), None)
        version = named["version"]
        return cls(filename, pretty(named["artist"]), pretty(named["title"]), int(version) if version else None)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> SongMeta:
        return cls(row["filename"], row["artist"], row["title"], row["version"])

    @property
    def name(self) -> str:
        return f"{self.artist} – {self.title}" if self.artist else self.title

    @property
    def key(self) -> tuple[str, str]:
        return self.artist.lower(), self.title.lower()

    def label(self, copies: int) -> str:
        """The version is only worth showing when there is more than one."""
        return f"{self.name} (v{self.version})" if copies > 1 and self.version is not None else self.name

    def to_json(self, copies: int) -> dict:
        return {"filename": self.filename, "artist": self.artist, "title": self.title,
                "version": self.version, "label": self.label(copies)}


def like_escaped(word: str) -> str:
    return "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


class Library:
    def __init__(self, db_path: str | Path, songs_dir: str | Path):
        self.db_path = Path(db_path)
        self.songs_dir = Path(songs_dir)
        self._seen = None                        # the songs folder's modification time at the last scan
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS songs (
                filename TEXT PRIMARY KEY, artist TEXT NOT NULL, title TEXT NOT NULL, version INTEGER)""")
        self.scan()

    def _db(self):
        return open_db(self.db_path)

    # ------------------------------------------------------------ the folder
    def scan(self) -> tuple[int, int]:
        """Add files that are new, forget files that are gone. Returns (added, removed)."""
        files = {p.name for p in self.songs_dir.iterdir() if p.suffix.lower() in SONG_EXT}
        with self._db() as c:
            known = {r["filename"] for r in c.execute("SELECT filename FROM songs")}
            fresh = [SongMeta.from_filename(f) for f in sorted(files - known)]
            c.executemany("INSERT INTO songs VALUES (?,?,?,?)", [(m.filename, m.artist, m.title, m.version) for m in fresh])
            c.executemany("DELETE FROM songs WHERE filename=?", [(f,) for f in known - files])
        self._seen = self.songs_dir.stat().st_mtime_ns
        return len(fresh), len(known - files)

    def _current(self) -> None:
        if self.songs_dir.stat().st_mtime_ns != self._seen:
            self.scan()

    # ------------------------------------------------------------ reading
    def _copies(self) -> Counter:
        with self._db() as c:
            return Counter((r["artist"].lower(), r["title"].lower())
                           for r in c.execute("SELECT artist, title FROM songs"))

    def label(self, filename: str) -> str:
        with self._db() as c:
            row = c.execute("SELECT * FROM songs WHERE filename=?", (filename,)).fetchone()
        if row is None:
            return Path(filename).stem
        meta = SongMeta.from_row(row)
        return meta.label(self._copies()[meta.key])

    def rows(self) -> list[dict]:
        self._current()
        copies = self._copies()
        with self._db() as c:
            found = c.execute("SELECT * FROM songs ORDER BY lower(artist), lower(title), version, filename").fetchall()
        return [SongMeta.from_row(r).to_json(copies[(r["artist"].lower(), r["title"].lower())]) for r in found]

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Every word of the query must appear somewhere in 'artist title', in any order."""
        self._current()
        copies = self._copies()
        words = query.lower().split()
        where = " AND ".join(["lower(artist || ' ' || title) LIKE ? ESCAPE '\\'"] * len(words)) or "1"
        with self._db() as c:
            found = c.execute(f"SELECT * FROM songs WHERE {where} "
                              "ORDER BY lower(artist), lower(title), version, filename LIMIT ?",
                              [*map(like_escaped, words), limit]).fetchall()
        return [SongMeta.from_row(r).to_json(copies[(r["artist"].lower(), r["title"].lower())]) for r in found]

    # ------------------------------------------------------------ editing
    def update(self, filename: str, artist: str, title: str, version: int | None, new_filename: str) -> None:
        """Save edits; if the file name changed, rename the file and everything that points at it."""
        artist, title, new_filename = artist.strip(), title.strip(), new_filename.strip()
        with self._db() as c:
            if c.execute("SELECT 1 FROM songs WHERE filename=?", (filename,)).fetchone() is None:
                raise FileNotFoundError(filename)
        if not title:
            raise ValueError("title can't be empty")
        if version is not None and version < 1:
            raise ValueError("version must be 1 or more")
        if new_filename != filename:
            self._rename(filename, new_filename)
        with self._db() as c:
            c.execute("UPDATE songs SET artist=?, title=?, version=? WHERE filename=?",
                      (artist, title, version, new_filename))

    def _rename(self, old: str, new: str) -> None:
        if Path(new).name != new or Path(new).suffix.lower() not in SONG_EXT:
            raise ValueError("file name must end in .mid, .midi or .kar and can't include a folder")
        source, target = self.songs_dir / old, self.songs_dir / new
        if target.exists():
            raise ValueError(f"{new} already exists")
        if not source.exists():
            raise FileNotFoundError(old)
        source.rename(target)
        with self._db() as c:
            c.execute("UPDATE songs SET filename=? WHERE filename=?", (new, old))
            c.execute("UPDATE schedules SET song=? WHERE song=?", (new, old))   # same database file
        self._seen = self.songs_dir.stat().st_mtime_ns

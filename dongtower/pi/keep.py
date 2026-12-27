"""Collect what should survive a power cut:  python3 pi/keep.py DATA_DIR OUT_DIR

Copies from the tower's data folder into an empty folder, changing nothing in DATA_DIR:
  songs/ uploaded/   everything
  settings.json      as is
  schedule.db        song titles and artists, but no schedules (they are not durable)
  profiles/          only the profile in use, with its test result
  recordings/        always empty
"""
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def profile_files(profiles: Path) -> list[Path]:
    """current.json, plus the newest test result it was adopted from (.json and .txt)."""
    current = profiles / "current.json"
    if not current.exists():
        return []
    adopted = current.read_bytes()
    tests = sorted(profiles.glob("profile-*.json"), reverse=True)
    source = next((t for t in tests if t.read_bytes() == adopted), None)
    result = [source, source.with_suffix(".txt")] if source else []
    return [current, *(f for f in result if f.exists())]


def keep_database(source: Path, dest: Path) -> None:
    with closing(sqlite3.connect(source)) as live, closing(sqlite3.connect(dest)) as kept:
        live.backup(kept)              # a consistent copy even while the server is writing
        with kept:
            kept.execute("DELETE FROM schedules")


def keep(data: Path, out: Path) -> None:
    for folder in ("songs", "uploaded"):
        shutil.copytree(data / folder, out / folder)
    for folder in ("profiles", "recordings"):
        (out / folder).mkdir()
    for f in profile_files(data / "profiles"):
        shutil.copy2(f, out / "profiles")
    if (data / "settings.json").exists():
        shutil.copy2(data / "settings.json", out)
    keep_database(data / "schedule.db", out / "schedule.db")


if __name__ == "__main__":
    keep(Path(sys.argv[1]), Path(sys.argv[2]))

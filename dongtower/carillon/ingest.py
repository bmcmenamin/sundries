"""Raw MIDI files in `uploaded/` become playable copies in `songs/`.

Each new file is simplified (carillon/simplify.py) and then fitted to the tower
(`validate.fit`, against the current profile) into `songs/<name>.auto-arranged.mid`. The raw
file is never touched. A file whose playable copy already exists is skipped, so after a
new tower test the copies are re-checked by the library, not rewritten.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import validate as V
from .library import SONG_EXT
from .profile import Profile
from .simplify import simplify_file


@dataclass(frozen=True)
class Ingested:
    source: str
    status: str      # PASS / WARN / FAIL as the tower sees it, or ERROR
    detail: str

    def to_json(self) -> dict:
        return {"source": self.source, "status": self.status, "detail": self.detail}


def playable_name(source: Path) -> str:
    return f"{source.stem}.auto-arranged.mid"


def pending(uploaded: Path, songs: Path) -> list[Path]:
    """Raw files that don't have a playable copy yet."""
    return sorted(
        p for p in uploaded.iterdir()
        if p.suffix.lower() in SONG_EXT
        and not p.name.lower().endswith((".auto-arranged.mid", ".tower.mid"))   # .tower.mid: the old name
        and not (songs / playable_name(p)).exists()
    )


def ingest_one(source: Path, songs: Path, profile: Profile) -> Ingested:
    """Simplify and fit one file. Anything wrong with the file is reported, never raised."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            simplified = Path(tmp) / f"{source.stem}.mid"
            if not simplify_file(source, simplified):
                return Ingested(source.name, "ERROR", "no melodic notes")
            fitted = V.fit(simplified, profile, songs / playable_name(source))
    except Exception as e:
        return Ingested(source.name, "ERROR", f"{type(e).__name__}: {e}")
    lost = fitted.n_in - fitted.n_kept
    return Ingested(source.name, fitted.check.status,
                    f"{fitted.n_kept} of {fitted.n_in} notes kept ({lost} dropped), key {fitted.transpose:+d}")

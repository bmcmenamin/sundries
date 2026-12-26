"""Unpack Lakh's Clean MIDI subset as ARTIST_NAME__SONG_NAME__ORDINAL.mid.

    python -m carillon.organize midi_data/clean_midi.tar.gz midi_data/named
"""

from __future__ import annotations

import re
import sys
import tarfile
import unicodedata
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path, PurePosixPath


def slug(text: str) -> str:
    plain = unicodedata.normalize("NFC", text).upper().replace("'", "")
    words = "_".join(re.findall(r"[^\W_]+", plain))
    # 100 bytes each keeps the whole filename under the 255-byte limit.
    return words.encode()[:100].decode(errors="ignore") or "UNKNOWN"


@dataclass(frozen=True, order=True)
class Source:
    """One archive member. Sort order: song, then the archive's own copy number."""

    artist: str
    song: str
    copy: int
    member: str

    @classmethod
    def from_member(cls, member: str) -> Source:
        path = PurePosixPath(member)
        title, copy = re.fullmatch(r"(.*?)(?:\.(\d+))?", path.stem).groups()
        return cls(slug(path.parent.name), slug(title), int(copy or 0), member)


def targets(members):
    """(member, new filename) pairs, ordinals counting from 1 within each song."""
    sources = sorted(map(Source.from_member, members))
    for (artist, song), group in groupby(sources, key=lambda s: (s.artist, s.song)):
        for ordinal, source in enumerate(group, 1):
            yield source.member, f"{artist}__{song}__{ordinal}.mid"


def main(archive: Path, out: Path) -> None:
    out.mkdir()
    with tarfile.open(archive) as tar:
        files = {m.name: m for m in tar if m.isfile() and m.name.lower().endswith(".mid")}
        names = dict(targets(files))
        # Archive order, so the gzip stream is never rewound. Output names are slugs,
        # so a hostile member path cannot escape `out`.
        for member, info in files.items():
            with open(out / names[member], "xb") as f:
                f.write(tar.extractfile(info).read())
    print(f"wrote {len(names)} files to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

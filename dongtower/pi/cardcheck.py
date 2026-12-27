"""Check installed files against Debian's checksums, reading the SD card itself.

`dpkg --verify` may read Linux's in-memory copy of a file, which can hide damage on the
card. This reads with O_DIRECT, which skips that copy. Changes nothing.

  python3 cardcheck.py      damaged files, one per line: "<package> <path>"

Exit status: 0 all good, 1 damage found. Run with sudo to cover files only root can read.
"""
import hashlib
import mmap
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

INFO = Path("/var/lib/dpkg/info")
DIVERSIONS = Path("/var/lib/dpkg/diversions")
CHUNK = 1 << 20
THREADS = 4


class Entry(NamedTuple):
    package: str
    path: str
    md5: str


class Result(NamedTuple):
    entry: Entry
    status: str  # ok | damaged | missing | unreadable


def entries(diverted: frozenset[str]) -> list[Entry]:
    lines = (
        (f.name.removesuffix(".md5sums"), line)
        for f in sorted(INFO.glob("*.md5sums"))
        for line in f.read_text(errors="surrogateescape").splitlines()
    )
    parsed = (Entry(pkg, "/" + line[34:], line[:32]) for pkg, line in lines if len(line) > 34)
    return [e for e in parsed if e.path not in diverted]


def direct_md5(path: str) -> str:
    digest = hashlib.md5()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, CHUNK) as buf:  # O_DIRECT needs page-aligned memory
            while n := os.readv(fd, [buf]):
                digest.update(buf[:n])
    finally:
        os.close(fd)
    return digest.hexdigest()


def check(entry: Entry) -> Result:
    try:
        return Result(entry, "ok" if direct_md5(entry.path) == entry.md5 else "damaged")
    except FileNotFoundError:
        return Result(entry, "missing")
    except PermissionError:
        return Result(entry, "unreadable")
    except OSError as e:
        print(f"read error: {entry.path}: {e}", file=sys.stderr)
        return Result(entry, "damaged")


def main() -> int:
    diverted = frozenset(DIVERSIONS.read_text().splitlines()) if DIVERSIONS.exists() else frozenset()
    with ThreadPoolExecutor(THREADS) as pool:
        results = list(pool.map(check, entries(diverted)))
    bad = [r for r in results if r.status == "damaged"]
    for r in bad:
        print(r.entry.package, r.entry.path)
    counts = {s: sum(r.status == s for r in results) for s in ("ok", "damaged", "missing", "unreadable")}
    print(" ".join(f"{k}={v}" for k, v in counts.items()), file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env bash
# Push arranged MIDI files to the Pi and fit them to the tower:  bash pi/push_songs.sh HOST file.mid [more.mid ...]
# Run from your computer (make songs SONGS="..."). The Pi only maps each song into the tower's range;
# arrange them first with `python -m carillon arrange`.
set -euo pipefail
HOST="$1"; shift
DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$DIR/.venv/bin/python"
DATA=carillon-data

[ "$#" -gt 0 ] || { echo "no files given"; exit 1; }
stems=()
for f in "$@"; do
  [ -f "$f" ] || { echo "not a file: $f"; exit 1; }
  name="$(basename "$f")"
  [[ "$name" =~ ^[A-Za-z0-9_.-]+\.(mid|midi|kar)$ ]] || { echo "file names may use letters, digits, _ . - only: $name"; exit 1; }
  case "$name" in *.auto-arranged.mid|*.tower.mid) echo "$name looks like a fitted copy, not a source file"; exit 1;; esac
  stems+=("${name%.*}")
done

rsync -az -- "$@" "$HOST:$DATA/uploaded/"

# A re-pushed song replaces its old fitted copy (the library keeps its title and artist edits).
old=(); for s in "${stems[@]}"; do old+=("$DATA/songs/$s.auto-arranged.mid"); done
ssh "$HOST" "rm -f -- ${old[*]}"

ssh "$HOST" 'curl -s -X POST http://localhost/api/library/refresh >/dev/null
  until curl -s http://localhost/api/library/refresh | grep -Eq "\"state\":\"(done|failed)\""; do sleep 1; done
  curl -s http://localhost/api/library/refresh' |
  "$PY" -c '
import json, sys
j = json.load(sys.stdin)
if j["state"] == "failed":
    sys.exit("refresh failed: " + str(j.get("error")))
for r in j["results"]:
    print("{}: {}  {}".format(r["source"], r["status"], r["detail"]))
print("{} fitted".format(len(j["results"])))
'

"""Load any recording a phone might upload (wav, m4a, webm, mp3, ...) as mono float."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def load_mono(path: str | Path, sr: int = 44100) -> tuple[np.ndarray, int]:
    path = Path(path)
    try:
        x, file_sr = sf.read(str(path), always_2d=True, dtype="float64")
        if file_sr == sr:
            return x.mean(axis=1), sr
    except Exception:
        pass
    # Anything soundfile can't read (m4a/aac/webm/opus) or needs resampling: ffmpeg.
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"Can't decode {path.name}: install ffmpeg")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "x.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path),
                        "-ac", "1", "-ar", str(sr), "-f", "wav", str(out)], check=True)
        x, _ = sf.read(str(out), dtype="float64")
    return x, sr

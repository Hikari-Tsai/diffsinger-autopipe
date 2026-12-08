"""Whole-song recordings -> loudness-matched 5-15 s segments (DiffSinger steps 2-3, CLI AudioSlicer).

Uses OpenVPI's audio-slicer (slicer2.py, the algorithm inside AudioSlicer.exe) with the tutorial's
defaults, then re-slices anything still longer than --max_len with gentler settings, and as a last
resort cuts it at the quietest point near the middle. Loudness is matched per SONG (one gain for
the whole recording, so dynamics inside the song are kept): the gain makes the median loudness of
that song's segments equal --target_lufs (use the median of the existing dataset's segments).

Output: <out>/<song>_<NNN>.wav (original sample rate, PCM_24) and <out>/slice_report.csv.
Also reports clipping (samples at full scale) per song, which loudness matching cannot fix.

  python slice_songs.py ~/diffsinger-work/myvoice/recordings ~/diffsinger-work/myvoice/segments --target_lufs -16
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SLICER_DIR = Path(os.environ.get("DSVB_ROOT", Path.home() / "diffsinger-work")) / "audio-slicer"


def get_slicer():
    sys.path.insert(0, str(SLICER_DIR))
    from slicer2 import Slicer  # noqa: E402
    return Slicer


def lufs(y: np.ndarray, sr: int) -> float:
    import pyloudnorm as pyln
    if len(y) < int(0.4 * sr):
        return float("-inf")
    return pyln.Meter(sr).integrated_loudness(y)


def slice_audio(y, sr, Slicer, threshold, min_length, min_interval, hop, max_sil):
    s = Slicer(sr=sr, threshold=threshold, min_length=min_length, min_interval=min_interval,
               hop_size=hop, max_sil_kept=max_sil)
    return s.slice(y)


def split_long(chunk, sr, Slicer, max_len, min_len):
    """Re-slice a too-long chunk with shorter silences, then cut at the quietest frame if needed."""
    if len(chunk) / sr <= max_len:
        return [chunk]
    for thr, interval in ((-35, 200), (-30, 150), (-25, 100)):
        parts = slice_audio(chunk, sr, Slicer, thr, int(min_len * 1000), interval, 10, 300)
        if len(parts) > 1:
            return [q for p in parts for q in split_long(p, sr, Slicer, max_len, min_len)]
    # no usable silence: cut at the lowest-energy 20 ms frame within the middle third
    hop = int(0.02 * sr)
    n = len(chunk) // hop
    rms = np.array([np.sqrt(np.mean(chunk[i * hop:(i + 1) * hop] ** 2)) for i in range(n)])
    lo, hi = n // 3, 2 * n // 3
    cut = (lo + int(np.argmin(rms[lo:hi]))) * hop
    return split_long(chunk[:cut], sr, Slicer, max_len, min_len) + split_long(chunk[cut:], sr, Slicer, max_len, min_len)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--target_lufs", type=float, default=None, help="median segment loudness to match")
    ap.add_argument("--threshold", type=float, default=-40.0, help="dB; raise for noisy audio")
    ap.add_argument("--min_length", type=int, default=5000, help="ms")
    ap.add_argument("--min_interval", type=int, default=300, help="ms")
    ap.add_argument("--max_sil_kept", type=int, default=1000, help="ms (tutorial default)")
    ap.add_argument("--max_len", type=float, default=15.0, help="s; longer segments are re-sliced")
    ap.add_argument("--min_len", type=float, default=2.0, help="s; shorter segments are dropped")
    a = ap.parse_args()

    Slicer = get_slicer()
    a.out.expanduser().mkdir(parents=True, exist_ok=True)
    rows = []
    for wav in sorted(a.src.expanduser().glob("*.wav")):
        y, sr = sf.read(str(wav), always_2d=True)
        y = y.mean(axis=1)
        clipped = int(np.sum(np.abs(y) >= 0.999))
        chunks = slice_audio(y, sr, Slicer, a.threshold, a.min_length, a.min_interval, 10, a.max_sil_kept)
        chunks = [q for c in chunks for q in split_long(c, sr, Slicer, a.max_len, a.min_len)]
        chunks = [c for c in chunks if len(c) / sr >= a.min_len]
        gain_db = 0.0
        if a.target_lufs is not None and chunks:
            med = float(np.median([v for v in (lufs(c, sr) for c in chunks) if np.isfinite(v)]))
            gain_db = a.target_lufs - med
            peak = max(np.abs(c).max() for c in chunks)
            if peak * 10 ** (gain_db / 20) > 0.99:  # never push anything into clipping
                gain_db = 20 * np.log10(0.99 / peak)
        g = 10 ** (gain_db / 20)
        for i, c in enumerate(chunks):
            name = f"{wav.stem}_{i:03d}"
            sf.write(str(a.out.expanduser() / f"{name}.wav"), c * g, sr, subtype="PCM_24")
            rows.append({"name": name, "song": wav.stem, "seconds": round(len(c) / sr, 2),
                         "lufs": round(lufs(c * g, sr), 1), "gain_db": round(gain_db, 2)})
        lens = [len(c) / sr for c in chunks]
        print(f"{wav.name}: {len(chunks)} segments, {min(lens):.1f}-{max(lens):.1f} s, "
              f"gain {gain_db:+.2f} dB, clipped samples {clipped}")
    with open(a.out.expanduser() / "slice_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

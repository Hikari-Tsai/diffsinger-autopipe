"""Whole-song recordings -> loudness-matched 2-15 s segments (DiffSinger steps 2-3, CLI AudioSlicer).

Uses OpenVPI's audio-slicer (slicer2.py, the algorithm inside AudioSlicer.exe) with the tutorial's
defaults, then re-slices anything still longer than --max_len with gentler settings, and as a last
resort cuts it at the quietest point near the middle. Loudness is matched per SONG (one gain for
the whole recording, so dynamics inside the song are kept): the gain makes the median loudness of
that song's segments equal --target_lufs. Peaks the gain would push past --ceiling are held back by
a look-ahead limiter (numpy-audio-limiter, MIT). With --no_limiter the gain itself is lowered
instead, so one loud peak can leave the whole song far below the target.
If one file joins recordings made with different microphone settings (the noise floor jumps), give
each its own gain with --gain_sections; do not use it for songs that are simply sung softer.

Recordings longer than --part_min minutes are read and sliced in parts, cut at the quietest second
near each boundary, because slicer2 needs about 10x the size of the audio it is given in memory.
Their segments are named <song>_p<NN>_<NNN>, so test-set picking treats each part like a song;
the gain is still shared by the whole recording.

Output: <out>/<song>_<NNN>.wav (original sample rate, mono, PCM_24) and <out>/slice_report.csv.
Also reports clipping (samples at full scale) per song, which loudness matching cannot fix.

  python slice_songs.py ~/diffsinger-work/myvoice/recordings ~/diffsinger-work/myvoice/segments
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SLICER_DIR = Path(os.environ.get("DSVB_ROOT", Path.home() / "diffsinger-work")) / "audio-slicer"


def get_slicer():
    sys.path.insert(0, str(SLICER_DIR))
    from slicer2 import Slicer  # noqa: E402
    return Slicer


def get_limiter():
    try:
        from numpy_audio_limiter import limit
    except ImportError:
        raise SystemExit("numpy-audio-limiter is not installed in this environment. Install it with\n"
                         f"  uv pip install --python {sys.executable} numpy-audio-limiter==0.2.0\n"
                         "or pass --no_limiter.")
    return limit


def lufs(y: np.ndarray, sr: int) -> float:
    import pyloudnorm as pyln
    if len(y) < int(0.4 * sr):
        return float("-inf")
    return pyln.Meter(sr).integrated_loudness(y.astype(np.float64))


def read_parts(wav: Path, part_sec: float):
    """Yield (mono float32 audio, clipped sample count) covering the file, about part_sec at a time.

    A cut is placed in the quietest second within 10% of part_sec around the boundary. Files up to
    1.1 x part_sec come back whole.
    """
    with sf.SoundFile(str(wav)) as f:
        sr, total, pos = f.samplerate, f.frames, 0
        longest, earliest = int(1.1 * part_sec * sr), int(0.9 * part_sec * sr)
        while pos < total:
            f.seek(pos)
            y = f.read(min(longest, total - pos), dtype="float32", always_2d=True).mean(axis=1)
            if len(y) == 0:
                raise SystemExit(f"{wav}: audio ends early, the file looks truncated")
            if pos + len(y) < total:
                tail = y[earliest:]
                n = len(tail) // sr
                rms = (tail[:n * sr].reshape(n, sr) ** 2).mean(axis=1)
                y = y[:earliest + int(rms.argmin()) * sr + sr // 2]
            pos += len(y)
            yield y, int(np.sum(np.abs(y) >= 0.999))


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


def limit_peaks(y, sr, limit, ceiling):
    """Look-ahead limiter: 5 ms attack, 80 ms release, output stays time-aligned with the input.

    Its smoothed gain can overshoot a little, so the threshold is lowered until the peak fits.
    """
    look = max(1, int(0.005 * sr))
    threshold = ceiling
    for _ in range(5):
        out = limit(np.ascontiguousarray(y, dtype=np.float32)[None], attack_coeff=0.005 ** (1 / look),
                    release_coeff=float(np.exp(-1 / (0.08 * sr))), delay=look, threshold=threshold)[0]
        peak = float(np.abs(out).max())
        if peak <= ceiling:
            return out
        threshold *= 0.999 * ceiling / peak
    return np.clip(out, -ceiling, ceiling)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--target_lufs", type=float, default=-16.0, help="median segment loudness to match (default -16)")
    ap.add_argument("--gain_sections", action="append", default=[], metavar="SONG=N[,N...]",
                    help="segment numbers (counted over the whole file, from 0) where a new recording starts, "
                         "e.g. song07=16; each section gets its own gain")
    ap.add_argument("--no_limiter", action="store_true", help="lower the gain instead of limiting peaks")
    ap.add_argument("--ceiling", type=float, default=-1.0, help="dBFS; highest peak after limiting")
    ap.add_argument("--min_lufs", type=float, default=-55.0,
                    help="segments quieter than this in the recording hold no singing and are dropped")
    ap.add_argument("--part_min", type=float, default=10.0, help="minutes; longer recordings are sliced in parts")
    ap.add_argument("--threshold", type=float, default=-40.0, help="dB; raise for noisy audio")
    ap.add_argument("--min_length", type=int, default=5000, help="ms")
    ap.add_argument("--min_interval", type=int, default=300, help="ms")
    ap.add_argument("--max_sil_kept", type=int, default=1000, help="ms (tutorial default)")
    ap.add_argument("--max_len", type=float, default=15.0, help="s; longer segments are re-sliced")
    ap.add_argument("--min_len", type=float, default=2.0, help="s; shorter segments are dropped")
    a = ap.parse_args()
    if a.part_min < 1:
        ap.error("--part_min must be at least 1")
    if a.ceiling > 0:
        ap.error("--ceiling must be 0 or lower")

    sections = {}
    for item in a.gain_sections:
        song, _, starts = item.partition("=")
        try:
            sections[song] = sorted({int(n) for n in starts.split(",")})
        except ValueError:
            ap.error(f"--gain_sections {item}: expected SONG=N[,N...]")

    Slicer = get_slicer()
    limit = None if a.no_limiter else get_limiter()
    ceiling = 10 ** (a.ceiling / 20)
    out = a.out.expanduser()
    wavs = sorted(a.src.expanduser().glob("*.wav"))
    if not wavs:
        raise SystemExit(f"no .wav files in {a.src}")
    unknown = set(sections) - {w.stem for w in wavs}
    if unknown:
        ap.error(f"--gain_sections: no recording named {', '.join(sorted(unknown))}")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for wav in wavs:
        # Raw segments wait on disk until the song's gain is known, so memory use does not grow with length.
        with tempfile.TemporaryDirectory(dir=out, prefix=".slicing_") as tmp:
            segs, clipped, silent, sr = [], 0, 0, sf.info(str(wav)).samplerate
            in_parts = sf.info(str(wav)).duration > 1.1 * a.part_min * 60
            for k, (y, n_clip) in enumerate(read_parts(wav, a.part_min * 60), 1):
                clipped += n_clip
                chunks = slice_audio(y, sr, Slicer, a.threshold, a.min_length, a.min_interval, 10, a.max_sil_kept)
                chunks = [q for c in chunks for q in split_long(c, sr, Slicer, a.max_len, a.min_len)]
                stem, i = f"{wav.stem}_p{k:02d}" if in_parts else wav.stem, 0
                for c in chunks:
                    if len(c) / sr < a.min_len:
                        continue
                    loud = lufs(c, sr)
                    if loud < a.min_lufs:
                        silent += 1
                        continue
                    raw = Path(tmp) / f"{i:03d}_{k}.wav"
                    sf.write(str(raw), c, sr, subtype="FLOAT")
                    segs.append((f"{stem}_{i:03d}", raw, loud, float(np.abs(c).max())))
                    i += 1
            if not segs:
                print(f"{wav.name}: no usable segments ({silent} silent ones dropped)")
                continue

            starts = [n for n in sections.get(wav.stem, []) if 0 < n < len(segs)]
            gains = []
            for i, j in zip([0] + starts, starts + [len(segs)]):
                gain_db = a.target_lufs - float(np.median([s[2] for s in segs[i:j]]))
                if a.no_limiter:  # never push anything into clipping
                    gain_db = min(gain_db, 20 * np.log10(0.99 / max(s[3] for s in segs[i:j])))
                gains += [gain_db] * (j - i)
            lens, louds, cuts = [], [], []
            for (name, raw, _, peak), gain_db in zip(segs, gains):
                g = 10 ** (gain_db / 20)
                y = sf.read(str(raw), dtype="float32")[0] * np.float32(g)
                cut_db = 0.0
                if limit is not None and peak * g > ceiling:
                    cut_db = 20 * np.log10(peak * g / ceiling)
                    y = limit_peaks(y, sr, limit, ceiling)
                sf.write(str(out / f"{name}.wav"), y, sr, subtype="PCM_24")
                lens.append(len(y) / sr)
                louds.append(lufs(y, sr))
                cuts.append(cut_db)
                rows.append({"name": name, "song": wav.stem, "seconds": round(lens[-1], 2),
                             "lufs": round(louds[-1], 1), "gain_db": round(gain_db, 2),
                             "limited_db": round(cut_db, 1)})
        print(f"{wav.name}: {len(segs)} segments, {min(lens):.1f}-{max(lens):.1f} s, "
              f"median {np.median(louds):.1f} LUFS, gain {' / '.join(f'{x:+.2f}' for x in dict.fromkeys(gains))} dB, clipped samples {clipped}, "
              f"silent segments dropped {silent}")
        if limit is not None:
            print(f"  limiter: {sum(c > 0 for c in cuts)} segments touched, "
                  f"{sum(c > 6 for c in cuts)} with peaks lowered by more than 6 dB (max {max(cuts):.1f} dB)")
    if not rows:
        raise SystemExit("no segments written")
    with open(out / "slice_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

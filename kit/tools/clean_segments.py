"""Find segments that would hurt training and move them out of segments/ (after forced alignment, step 5).

Nothing is deleted, and without --write nothing is moved: the first run only prints and writes
<data>/analysis/selection.csv. The first rule that matches wins:
  duplicate           the same recording as a segment that is kept (exported twice, or pasted);
                      singing the same line again is not a duplicate      -> segments_removed/
  crushed             > 25% of the phonemes are shorter than 20 ms: the lyric does not fit
  lyric mismatch      > 50% of the syllables differ from a second speech recogniser (--second, see
                      second_asr.py) and > 8% of the phonemes are crushed
  unlabelled singing  > 35% of the voiced time lies outside the phonemes: words are missing. Needs
                      the pitch cache <data>/stats/f0.npz from dataset_stats.py
The last three go to segments_suspect/ with their TextGrid: listen, fix the .lab, align again.

  python clean_segments.py ~/diffsinger-work/myvoice --lang ja --dict dictionary-ja.txt
  python clean_segments.py ~/diffsinger-work/myvoice --lang ja --dict dictionary-ja.txt --write

Requires: numpy, scipy, soundfile, textgrid (all in venv_hfa).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, oaconvolve, resample_poly, sosfiltfilt

import whisper_lab

SILENCE = ("SP", "AP", "EP", "")
ENV_SEC, WAVE_SEC = 5.0, 1.5  # length compared by loudness curve, then by waveform


def song_of(name: str) -> str:
    """song_p01_023 / song_023 -> song"""
    return re.sub(r"(_p\d+)?_\d+$", "", name)


# ---------------------------------------------------------------- duplicates
def middle(y: np.ndarray, n: int) -> np.ndarray:
    a = max(0, (len(y) - n) // 2)
    return y[a:a + n]


def correlate(track: np.ndarray, q: np.ndarray, conv, floor: float, centre: bool) -> np.ndarray:
    """Normalised correlation of q with every position of track."""
    n, q = len(q), q - q.mean()
    total = np.cumsum(np.r_[0, track.astype(np.float64) ** 2])
    energy = total[n:] - total[:-n]
    if centre:
        s = np.cumsum(np.r_[0, track.astype(np.float64)])
        energy = energy - (s[n:] - s[:-n]) ** 2 / n
    return conv(track, q[::-1], mode="valid") / np.sqrt(np.sum(q ** 2) * np.maximum(energy, floor) + 1e-12)


def loudness_curve(wav: Path) -> np.ndarray:
    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y = sosfiltfilt(butter(2, [200, 8000], "bandpass", fs=sr, output="sos"), y.mean(axis=1))
    hop = sr // 100
    n = len(y) // hop
    return np.maximum(10 * np.log10((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-9), -60)


def find_duplicates(wavs: list[Path], workers: int) -> dict[str, tuple[str, float]]:
    """{dropped name: (kept name, waveform correlation)}

    Loudness curves find candidates quickly; the waveform decides, because two performances of one
    line can have similar curves but never the same samples.
    """
    names, path = [w.stem for w in wavs], {w.stem: w for w in wavs}
    with ThreadPoolExecutor(workers) as ex:
        curves = dict(zip(names, ex.map(loudness_curve, wavs)))
        songs = {}
        for n in names:
            songs.setdefault(song_of(n), []).append(n)
        tracks = {s: (np.concatenate([curves[n] for n in ns]), np.cumsum([0] + [len(curves[n]) for n in ns]), ns)
                  for s, ns in songs.items()}

        def candidates(name):
            q, found = middle(curves[name], int(ENV_SEC * 100)), []
            for track, start, ns in tracks.values():
                if len(track) <= len(q):
                    continue
                r = correlate(track, q, oaconvolve, 1e-2 * len(q), True)
                if name in ns:  # not itself
                    i = ns.index(name)
                    r[max(0, start[i] - len(q)):start[i + 1]] = 0
                k = int(r.argmax())
                if r[k] > 0.85:
                    found.append((name, ns[int(np.searchsorted(start, k + len(q) // 2, side="right")) - 1]))
            return found

        def confirm(pair):
            a, b = ([sf.read(str(path[n]), dtype="float32", always_2d=True)[0].mean(axis=1) for n in pair])
            sr = sf.info(str(path[pair[0]])).samplerate
            if sr != sf.info(str(path[pair[1]])).samplerate:
                return 0.0
            down = max(1, sr // 5500)
            a, b = resample_poly(a, 1, down), resample_poly(b, 1, down)
            q = middle(a, int(WAVE_SEC * sr / down))
            return float(np.abs(correlate(b, q, fftconvolve, 1e-3, False)).max()) if len(b) >= len(q) else 0.0

        pairs = sorted({p for f in ex.map(candidates, names) for p in f})
        scores = list(ex.map(confirm, pairs))
    length, drop = {n: len(curves[n]) for n in names}, {}
    for (a, b), r in sorted(zip(pairs, scores), key=lambda t: -t[1]):
        if r < 0.9 or a in drop or b in drop:
            continue
        keep, lose = sorted((a, b), key=lambda n: (-length[n], n))  # the longer cut, else the first
        drop[lose] = (keep, r)
    return drop


# ---------------------------------------------------------------- lyrics against the alignment
def difference(a: list[str], b: list[str]) -> float:
    """Edit distance between two syllable lists, 0 = same, 1 = nothing in common."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d = d, [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (x != y))
    return d[-1] / max(len(a), len(b), 1)


def read_phones(tg: Path) -> list[tuple[float, float]]:
    import textgrid
    tiers = {t.name: t for t in textgrid.TextGrid.fromFile(str(tg))}
    return [(x.minTime, x.maxTime) for x in tiers["phones"] if x.mark not in SILENCE]


def crushed_share(phones) -> float:
    return sum(e - s < 0.02 for s, e in phones) / max(len(phones), 1)


def unlabelled_share(phones, f0: np.ndarray) -> float:
    voiced = (f0[0] > 60) & (f0[1] > np.percentile(f0[1], 95) - 25)
    covered = np.zeros(len(voiced), bool)
    for s, e in phones:
        covered[max(0, int(s * 100) - 3):int(e * 100) + 3] = True
    return float((voiced & ~covered).sum() / max(voiced.sum(), 1))


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path, help="singer folder with segments/ and TextGrid/")
    ap.add_argument("--lang", choices=("zh", "ja", "en"), required=True)
    ap.add_argument("--dict", type=Path, required=True, help="the dictionary used for alignment")
    ap.add_argument("--second", type=Path, help="CSV with name,text from another recogniser (second_asr.py)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--write", action="store_true", help="move the rejected segments")
    a = ap.parse_args()

    data = a.data.expanduser()
    seg, tgs = data / "segments", data / "TextGrid"
    wavs = sorted(w for w in seg.glob("*.wav") if w.with_suffix(".lab").exists())
    if not wavs:
        raise SystemExit(f"no .wav with a .lab in {seg}")
    missing = [w.stem for w in wavs if not (tgs / f"{w.stem}.TextGrid").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} segments have no TextGrid (first: {missing[0]}): run the alignment step first")
    f0 = {}
    if (data / "stats/f0.npz").exists():
        with np.load(data / "stats/f0.npz") as z:
            f0 = {k: z[k] for k in z.files}
    no_pitch = sum(w.stem not in f0 for w in wavs)
    if no_pitch:
        print(f"note: no pitch for {no_pitch} segments, 'unlabelled singing' is not checked there (run dataset_stats.py first)")
    second = {r["name"]: r["text"] for r in read_csv(a.second)} if a.second else {}
    if not second:
        print("note: no --second transcript, 'lyric mismatch' is not checked")
    heard = {r["name"]: r["raw_text"] for r in read_csv(seg / "whisper_lab_report.csv")} \
        if (seg / "whisper_lab_report.csv").exists() else {}
    whisper_lab.JA_SOKUON = "drop"  # as in the guide; っ is not compared
    vocab = whisper_lab.load_dict(a.dict.expanduser())

    drop, rows = find_duplicates(wavs, a.workers), []
    for w in wavs:
        n, phones = w.stem, read_phones(tgs / f"{w.stem}.TextGrid")
        lab = [s for s in w.with_suffix(".lab").read_text(encoding="utf-8").split() if s != "cl"]
        crushed = crushed_share(phones)
        missed = unlabelled_share(phones, f0[n]) if n in f0 else None
        diff = difference(lab, whisper_lab.G2P[a.lang](second[n], vocab)[0]) if n in second else None
        if n in drop:
            why = "duplicate"
        elif crushed > 0.25:
            why = "crushed"
        elif diff is not None and diff > 0.5 and crushed > 0.08:
            why = "lyric mismatch"
        elif missed is not None and missed > 0.35:
            why = "unlabelled singing"
        else:
            why = ""
        rows.append({"name": n, "song": song_of(n), "sec": round(sf.info(str(w)).duration, 2), "use": int(not why), "why": why,
                     "crushed": round(crushed, 3), "unlabelled": "" if missed is None else round(missed, 3),
                     "diff": "" if diff is None else round(diff, 3), "same_as": drop[n][0] if n in drop else "",
                     "text": heard.get(n, ""), "second_text": second.get(n, "")})

    def total(q):
        return f"{len(q):5d} segments {sum(r['sec'] for r in q) / 60:6.1f} min"
    print(f"{'all':20s}{total(rows)}\n{'keep':20s}{total([r for r in rows if r['use']])}")
    for why in ("duplicate", "crushed", "lyric mismatch", "unlabelled singing"):
        print(f"{why:20s}{total([r for r in rows if r['why'] == why])}")
    for song in sorted({r["song"] for r in rows}):
        q = [r for r in rows if r["song"] == song]
        print(f"  {song}: {total(q)} -> {total([r for r in q if r['use']])}")
    odd = [r["name"] for r in rows if r["use"] and r["diff"] != "" and r["diff"] > 0.5]
    if odd:
        print(f"kept, but the two recognisers disagree by more than half, worth a listen: {' '.join(odd)}")

    (data / "analysis").mkdir(exist_ok=True)
    report = data / "analysis/selection.csv"
    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"report: {report}")
    if not a.write:
        print("nothing moved; add --write to move the rejected segments")
        return
    for r in rows:
        if r["use"]:
            continue
        to = data / ("segments_removed" if r["why"] == "duplicate" else "segments_suspect")
        (to / "TextGrid").mkdir(parents=True, exist_ok=True)
        for ext in (".wav", ".lab", ".json"):
            if (seg / (r["name"] + ext)).exists():
                shutil.move(str(seg / (r["name"] + ext)), str(to / (r["name"] + ext)))
        shutil.move(str(tgs / (r["name"] + ".TextGrid")), str(to / "TextGrid" / (r["name"] + ".TextGrid")))
    print(f"moved {sum(not r['use'] for r in rows)} segments")


if __name__ == "__main__":
    main()

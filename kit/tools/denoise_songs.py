"""Noisy whole-song recordings -> denoised recordings, ready for slice_songs.py (optional step before slicing).

Runs a singing-friendly denoise model (Mel-Band RoFormer by aufr33, through python-audio-separator,
MIT) over every .wav, then removes rumble below the voice with a zero-phase high-pass. Speech
denoisers such as DeepFilterNet are not used because they also remove parts of sung notes.

The level of the singing is not changed here: audio-separator lowers the gain of anything that peaks
above its threshold, so each part is scaled down before the model and scaled back afterwards.
Loudness matching and limiting happen later, in slice_songs.py, on the clean audio.

Output: <out>/<song>.wav (44.1 kHz, mono, PCM_24, same length as the input) and
<out>/denoise_report.csv. Songs that are already done are skipped, so a stopped run can be repeated.

  python denoise_songs.py ~/diffsinger-work/myvoice/recordings ~/diffsinger-work/myvoice/recordings_dn
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from slice_songs import read_parts

SR = 44100
MODEL = "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt"
MODEL_DIR = Path(os.environ.get("DSVB_ROOT", Path.home() / "diffsinger-work")) / "downloads" / "denoise_models"
HEADROOM = 0.5  # peak level given to the model


def ensure_ffmpeg(tmp: Path):
    """audio-separator needs an ffmpeg command; use the one from imageio-ffmpeg if there is none."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit("ffmpeg not found. Install it, or add imageio-ffmpeg to this environment.")
    exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    target = tmp / ("ffmpeg" + exe.suffix)
    try:
        target.symlink_to(exe)
    except OSError:  # Windows without symlink rights
        shutil.copy(exe, target)
    os.environ["PATH"] = f"{tmp}{os.pathsep}{os.environ['PATH']}"


def frame_db(y: np.ndarray, sr: int) -> np.ndarray:
    hop = int(0.05 * sr)
    n = len(y) // hop
    return 10 * np.log10((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-10)


def song_stats(wav: Path, done: Path) -> dict:
    """Compare a recording with its denoised version.

    The noise floor is taken from the quietest 2% of the recording: dense songs have few real pauses,
    and a wider share would mostly hold breaths and note tails, which the model is meant to keep.
    """
    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    b, c = frame_db(y.mean(axis=1), sr), frame_db(sf.read(str(done), dtype="float32")[0], SR)
    n = min(len(b), len(c))
    b, c = b[:n], c[:n]
    quiet, sung = b <= np.percentile(b, 2), b >= np.percentile(b, 60)
    return {"song": wav.stem, "minutes": round(n * 0.05 / 60, 2),
            "floor_before_db": round(float(np.median(b[quiet])), 1),
            "floor_after_db": round(float(np.median(c[quiet])), 1),
            "sung_change_db": round(float(np.median((c - b)[sung])), 2)}


def denoise_part(sep, y: np.ndarray, sr: int, tmp: Path) -> np.ndarray:
    """Run one mono part through the model; returns mono audio at SR with the original gain."""
    peak = float(np.abs(y).max())
    if peak == 0:
        return np.zeros(round(len(y) * SR / sr), dtype=np.float32)
    g = min(1.0, HEADROOM / peak)
    src = tmp / "part.wav"
    sf.write(str(src), np.stack([y, y], axis=1) * np.float32(g), sr, subtype="FLOAT")
    sep.separate(str(src), {"dry": "part_dry", "other": "part_other"})
    out, out_sr = sf.read(str(tmp / "part_dry.wav"), dtype="float32", always_2d=True)
    if out_sr != SR:
        raise SystemExit(f"unexpected model output rate {out_sr}")
    want = round(len(y) * SR / sr)
    if abs(len(out) - want) > 0.05 * SR:
        raise SystemExit(f"model output is {len(out)} samples, expected {want}")
    out = out.mean(axis=1) / np.float32(g)
    return np.pad(out, (0, max(0, want - len(out))))[:want]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default=MODEL, help="audio-separator denoise model with a 'dry' stem")
    ap.add_argument("--model_dir", type=Path, default=MODEL_DIR, help="models are downloaded here once (about 1 GB)")
    ap.add_argument("--highpass", type=float, default=60.0, help="Hz; 0 turns it off")
    ap.add_argument("--part_min", type=float, default=10.0, help="minutes; longer recordings are processed in parts")
    ap.add_argument("--overwrite", action="store_true", help="redo songs that already have an output")
    a = ap.parse_args()
    if a.part_min < 1:
        ap.error("--part_min must be at least 1")

    src, out = a.src.expanduser(), a.out.expanduser()
    if src.resolve() == out.resolve():
        ap.error("out must be a different folder, the recordings are never overwritten")
    wavs = sorted(src.glob("*.wav"))
    if not wavs:
        raise SystemExit(f"no .wav files in {src}")
    out.mkdir(parents=True, exist_ok=True)
    report = out / "denoise_report.csv"
    rows = {}
    if report.exists():
        with open(report, newline="", encoding="utf-8") as f:
            rows = {r["song"]: r for r in csv.DictReader(f)}
    todo = [w for w in wavs if a.overwrite or not (out / w.name).exists()]
    print(f"{len(wavs)} recordings, {len(wavs) - len(todo)} already done", flush=True)
    if not todo:
        return

    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, a.highpass, "highpass", fs=SR, output="sos") if a.highpass > 0 else None
    with tempfile.TemporaryDirectory(prefix="denoise_") as t:
        tmp = Path(t)
        ensure_ffmpeg(tmp)
        import torch
        from audio_separator.separator import Separator
        if not torch.cuda.is_available():
            print("warning: no GPU visible, this will be very slow", flush=True)
        sep = Separator(model_file_dir=str(a.model_dir.expanduser()), output_dir=str(tmp), output_format="WAV",
                        normalization_threshold=1.0, log_level=logging.ERROR)
        sep.load_model(a.model)
        for wav in todo:
            t0, sr = time.time(), sf.info(str(wav)).samplerate
            dry = []
            for y, _ in read_parts(wav, a.part_min * 60):
                dry.append(denoise_part(sep, y, sr, tmp))
            y = np.concatenate(dry)
            if sos is not None:
                y = sosfiltfilt(sos, y).astype(np.float32)
            peak = float(np.abs(y).max())
            if peak > 0.999:  # rare: the file would clip on writing
                y *= 0.999 / peak
                print(f"  {wav.name}: lowered by {20 * np.log10(peak / 0.999):.1f} dB to avoid clipping", flush=True)
            part = out / f".{wav.name}.part"
            sf.write(str(part), y, SR, subtype="PCM_24", format="WAV")
            part.replace(out / wav.name)

            rows[wav.stem] = song_stats(wav, out / wav.name)
            with open(report, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, list(rows[wav.stem]))
                w.writeheader()
                w.writerows(rows[k] for k in sorted(rows))
            r = rows[wav.stem]
            print(f"{wav.name}: {r['minutes']} min in {time.time() - t0:.0f} s, noise floor {r['floor_before_db']} -> "
                  f"{r['floor_after_db']} dB, singing {r['sung_change_db']:+.2f} dB", flush=True)
            if abs(r["sung_change_db"]) > 1:
                print("  the level of the singing changed: listen to this one", flush=True)


if __name__ == "__main__":
    main()

"""Second transcript of every segment with SenseVoice, on this computer (optional, for clean_segments.py --second).

Whisper sometimes writes fluent but wrong lyrics. Another recogniser makes different mistakes, so
lines where both disagree are the ones to check. Runs on the CPU and uploads nothing; the model
(about 230 MB) is downloaded once. Lines already in the CSV are skipped, so a stopped run can be repeated.

  python second_asr.py ~/diffsinger-work/myvoice/segments ~/diffsinger-work/myvoice/second_asr.csv --lang ja

Requires: sherpa-onnx, scipy, soundfile.
"""
from __future__ import annotations

import argparse
import csv
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

URL = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/"
MODEL_DIR = Path(os.environ.get("DSVB_ROOT", Path.home() / "diffsinger-work")) / "downloads" / "sensevoice"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("segments", type=Path)
    ap.add_argument("out", type=Path, help="CSV to write (name,text)")
    ap.add_argument("--lang", choices=("zh", "ja", "en"), required=True)
    ap.add_argument("--model_dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()

    import sherpa_onnx
    a.model_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tokens.txt", "model.int8.onnx"):
        if not (a.model_dir / name).exists():
            print(f"downloading {name}", flush=True)
            urllib.request.urlretrieve(URL + name, a.model_dir / (name + ".part"))
            (a.model_dir / (name + ".part")).replace(a.model_dir / name)

    done = set()
    if a.out.exists():
        with open(a.out, encoding="utf-8", newline="") as f:
            done = {r["name"] for r in csv.DictReader(f)}
    wavs = sorted(w for w in a.segments.expanduser().glob("*.wav") if w.stem not in done)
    print(f"{len(done)} done, {len(wavs)} to do", flush=True)
    local, lock = threading.local(), threading.Lock()

    def run(w: Path) -> None:
        if not hasattr(local, "model"):
            local.model = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(a.model_dir / "model.int8.onnx"), tokens=str(a.model_dir / "tokens.txt"),
                num_threads=1, language=a.lang, use_itn=False)
        y, sr = sf.read(str(w), dtype="float32", always_2d=True)
        g = gcd(sr, 16000)
        stream = local.model.create_stream()
        stream.accept_waveform(16000, resample_poly(y.mean(axis=1), 16000 // g, sr // g))
        local.model.decode_stream(stream)
        text = stream.result.text
        with lock:
            writer.writerow([w.stem, text])
            f.flush()

    with open(a.out, "a", encoding="utf-8", newline="") as f, ThreadPoolExecutor(a.workers) as ex:
        writer = csv.writer(f)
        if not done:
            writer.writerow(["name", "text"])
        for i, _ in enumerate(ex.map(run, wavs), 1):
            if i % 100 == 0 or i == len(wavs):
                print(f"{i}/{len(wavs)}", flush=True)


if __name__ == "__main__":
    main()

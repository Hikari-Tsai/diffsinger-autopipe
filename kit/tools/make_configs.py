"""Write the acoustic + variance training configs for one singer from DiffSinger's templates.

What it sets (everything else stays as in configs/templates/):
  dictionaries      {<lang>: <dictionary>} only (the templates also list zh, which would mix phoneme sets)
  datasets          one singer: raw_data_dir, speaker, language, test_prefixes
  test_prefixes     picked automatically (see below) unless --test is given
  binary_data_dir   data/<spk>_acoustic/binary and data/<spk>_variance/binary (must differ)
  pe                rmvpe (better than parselmouth on singing)
  merged phonemes   dictionary phonemes that never occur in the data are merged into a similar one
                    (DiffSinger stops otherwise); override with --merge ky=k
  variance          predict_dur + predict_pitch on (the template has every prediction off)
  batch size        scaled down for --vram below 24 GB
  ds_workers        1 on Windows (more data loader processes run out of page file)
  finetune          --finetune_acoustic / --finetune_variance continue from an existing checkpoint

Test set: segments in the test set are NOT trained on; they are what TensorBoard plays back and
plots. The picker takes 5-12 s segments that are mostly singing, one mid-range and one high
segment per recording (by the notes GAME wrote), up to --n_test segments.

Run it from the DiffSinger folder, after step 8 (the csv needs note_seq):
  python make_configs.py --spk myvoice --lang ja --raw ~/diffsinger-work/myvoice/raw \
      --dict dictionaries/dictionary-ja.txt --vram 16
"""
import argparse
import os
import re
from pathlib import Path

import yaml

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note2midi(n):
    n = re.sub(r"[+-]\d+$", "", n)
    return NAMES.index(n[:-1]) + 12 * (int(n[-1]) + 1)


def pick_test(csv_path, n_test):
    import csv
    import statistics
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if not rows or "note_seq" not in rows[0]:
        raise SystemExit(f"{csv_path} has no note_seq column: run step 8 (add_ph_num + GAME) first")
    songs = {}
    for r in rows:
        dur = sum(map(float, r["ph_dur"].split()))
        notes = [(note2midi(n), float(d)) for n, d in zip(r["note_seq"].split(), r["note_dur"].split()) if n != "rest"]
        voiced = sum(d for _, d in notes)
        if not (5 <= dur <= 12) or not notes or voiced / dur < 0.6:
            continue
        ms = sorted(m for m, d in notes for _ in range(max(1, int(d * 20))))
        r["_med"], r["_top"] = statistics.median(ms), ms[int(0.95 * (len(ms) - 1))]
        songs.setdefault(re.sub(r"_\d+$", "", r["name"]), []).append(r)
    pick = []
    for segs in songs.values():
        hi = max(segs, key=lambda r: r["_top"])
        mid = sorted(segs, key=lambda r: r["_med"])[len(segs) // 2]
        pick += [hi["name"]] + ([mid["name"]] if mid is not hi else [])
    if len(pick) > n_test:  # keep the spread: highest first, then fill
        pick = pick[::2][:n_test] if len(pick[::2]) >= n_test else (pick[::2] + pick[1::2])[:n_test]
    # few recordings: top up with the remaining usable segments, spread over the pitch range
    rest = sorted((r for segs in songs.values() for r in segs if r["name"] not in pick), key=lambda r: r["_med"])
    want = min(n_test, 3)
    while len(pick) < want and rest:
        pick.append(rest.pop(len(rest) // 2)["name"])
    if len(pick) < 3:
        raise SystemExit("fewer than 3 usable test segments; pass --test name1 name2 ... yourself")
    return pick


def plan_merges(csv_path, dict_path, manual):
    """DiffSinger refuses to train when a dictionary phoneme never occurs in the data. Rare phonemes
    (ja: ky, gw, v, cl ...) are merged into the closest phoneme that does occur, so they share its
    embedding: the voicebank can still sing them, only less precisely."""
    import csv
    used = {p for r in csv.DictReader(open(csv_path, encoding="utf-8")) for p in r["ph_seq"].split()}
    phones = set()
    for line in Path(dict_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            phones.update(line.split("\t", 1)[1].split())
    missing = sorted(phones - used - {"SP", "AP"})
    fixed = dict(m.split("=", 1) for m in manual)
    groups, unresolved = {}, []
    for p in missing:
        cands = [fixed.get(p), {"cl": "SP", "v": "b", "f": "h", "j": "z"}.get(p), p.rstrip("yw"), p[:1]]
        target = next((c for c in cands if c and c != p and (c in used or c == "SP")), None)
        if target:
            groups.setdefault(target, [target]).append(p)
        else:
            unresolved.append(p)
    if unresolved:
        raise SystemExit(f"phonemes never sung in the data and no similar phoneme to merge into: {unresolved}\n"
                         f"record lines that use them, or pass --merge PHONEME=SIMILAR_PHONEME")
    return missing, list(groups.values())


ap = argparse.ArgumentParser()
ap.add_argument("--spk", required=True, help="singer id, letters/digits/underscore")
ap.add_argument("--lang", required=True, help="language code used in the dictionary, e.g. ja / zh / en")
ap.add_argument("--raw", required=True, help="dataset folder from step 7 (has wavs/ and transcriptions.csv)")
ap.add_argument("--dict", required=True, help="dictionary .txt, the same one used for the labels")
ap.add_argument("--vram", type=float, default=24, help="GPU memory in GB; below 24 the batch is scaled down")
ap.add_argument("--max_updates", type=int, help="training steps (template default: acoustic 100k-160k, variance 160k)")
ap.add_argument("--n_test", type=int, default=10)
ap.add_argument("--test", nargs="*", help="explicit test segment names (without .wav)")
ap.add_argument("--finetune_acoustic", help="checkpoint .ckpt to continue the acoustic model from")
ap.add_argument("--finetune_variance", help="checkpoint .ckpt to continue the variance model from")
ap.add_argument("--hidden_size", type=int, help="only when finetuning a model trained with another hidden_size")
ap.add_argument("--merge", nargs="*", default=[], help="manual merges for rare phonemes, e.g. --merge ky=k cl=SP")
ap.add_argument("--workers", type=int, default=1 if os.name == "nt" else None,
                help="data loader processes (Windows default 1: every process loads its own copy of torch, "
                     "and more of them run out of page file -> WinError 1455)")
a = ap.parse_args()

raw = Path(a.raw).expanduser().resolve()
test = a.test or pick_test(raw / "transcriptions.csv", a.n_test)
print("test set:", " ".join(test))
missing, merges = plan_merges(raw / "transcriptions.csv", a.dict, a.merge)
if merges:
    print(f"{len(missing)} phonemes never occur in your data and are merged into similar ones:")
    print("   " + "  ".join("[" + " ".join(g) + "]" for g in merges))
    print("   the voicebank can still sing them; record lines that use them for a better result")
    if a.finetune_acoustic or a.finetune_variance:
        print("   NOTE: finetuning needs the same merges as the old model, or its weights will not load")
scale = min(1.0, a.vram / 24)

for kind in ["acoustic", "variance"]:
    tpl = Path(f"configs/templates/config_{kind}.yaml")
    if not tpl.exists():
        raise SystemExit(f"{tpl} not found: run this from the DiffSinger folder")
    c = yaml.safe_load(tpl.read_text(encoding="utf-8"))
    c["dictionaries"] = {a.lang: Path(a.dict).as_posix()}
    c["merged_phoneme_groups"] = merges
    c["datasets"] = [{"raw_data_dir": raw.as_posix(), "speaker": a.spk, "spk_id": 0,
                      "language": a.lang, "test_prefixes": test}]
    c["binary_data_dir"] = f"data/{a.spk}_{kind}/binary"
    c.setdefault("binarization_args", {})["num_workers"] = 0
    if a.workers is not None:
        c["ds_workers"] = max(1, a.workers)
    c["pe"], c["pe_ckpt"] = "rmvpe", "checkpoints/rmvpe/model.pt"
    c["use_spk_id"], c["num_spk"], c["use_lang_id"], c["num_lang"] = False, 1, False, 1
    if kind == "variance":
        # the template ships with every prediction off (= nothing to train); one model predicts
        # phoneme durations + pitch, and is packed into both dsdur/ and dspitch/
        c["predict_dur"], c["predict_pitch"] = True, True
    if scale < 1:
        c["max_batch_frames"] = int(c["max_batch_frames"] * scale) // 1000 * 1000
        c["max_batch_size"] = max(8, int(c["max_batch_size"] * scale) // 8 * 8)
    if a.max_updates:
        c["max_updates"] = a.max_updates
    # checkpoints are saved at validation; a short run must still validate (and save) at least twice
    if c["val_check_interval"] > c["max_updates"] // 2:
        c["val_check_interval"] = max(50, c["max_updates"] // 2)
    ft = a.finetune_acoustic if kind == "acoustic" else a.finetune_variance
    if ft:
        c.update(finetune_enabled=True, finetune_ckpt_path=Path(ft).as_posix(), finetune_ignored_params=[])
    if a.hidden_size:
        c["hidden_size"] = a.hidden_size
    out = Path(f"configs/config_{kind}_{a.spk}.yaml")
    out.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"{out}  batch {c['max_batch_frames']} frames / {c['max_batch_size']}  max_updates {c['max_updates']}")

"""Package DiffSinger ONNX exports into an OpenUtau voicebank folder + zip.

Layout (OpenUtau DiffSinger):
  <name>/            acoustic export + character.txt/yaml + dsdict.yaml + images
  <name>/dsdur/      variance export (duration)
  <name>/dspitch/    variance export (pitch)
  <name>/dsvocoder/  vocoder.onnx + vocoder.yaml (unpacked from an .oudep)

Nothing else is required: character.yaml (singer type + phonemizer) is written for you, and
dsdict.yaml is generated from the dictionary that the export copied (make_dsdict.py).
Optional: --image (icon, square) and --portrait (full-body picture shown behind the piano roll),
or --template <old voicebank folder> to reuse its pictures, character.yaml and dsdict.yaml.

  python package_bank.py --acoustic exports/myvoice_acoustic --variance exports/myvoice_variance \
      --vocoder pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep --lang ja \
      --name myvoice_v1 --singer MyVoice --author "your name" --version v1 --image icon.jpg
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import zipfile

import yaml

PHONEMIZERS = {
    "ja": "OpenUtau.Core.DiffSinger.DiffSingerJapanesePhonemizer",
    "zh": "OpenUtau.Core.DiffSinger.DiffSingerChinesePhonemizer",
    "en": "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer",
}

ap = argparse.ArgumentParser()
ap.add_argument("--acoustic", required=True, help="acoustic export folder (scripts/export.py acoustic --out ...)")
ap.add_argument("--variance", required=True, help="variance export folder (scripts/export.py variance --out ...)")
ap.add_argument("--vocoder", required=True, help=".oudep vocoder file, unpacked into dsvocoder/")
ap.add_argument("--name", required=True, help="folder / zip name, e.g. myvoice_v1")
ap.add_argument("--singer", required=True, help="singer name shown in OpenUtau")
ap.add_argument("--lang", choices=sorted(PHONEMIZERS), help="picks the default phonemizer (not needed with --template)")
ap.add_argument("--author", default="")
ap.add_argument("--version", default="")
ap.add_argument("--web", default="")
ap.add_argument("--image", help="icon picture (jpg/png)")
ap.add_argument("--portrait", help="full-body picture (png)")
ap.add_argument("--template", help="old voicebank folder to copy pictures / character.yaml / dsdict.yaml from")
ap.add_argument("--dsdict", help="dsdict.yaml to use instead of generating one")
ap.add_argument("--out", default="OpenUtau_Package")
a = ap.parse_args()

A, V = pathlib.Path(a.acoustic), pathlib.Path(a.variance)
T = pathlib.Path(a.template) if a.template else None
P = pathlib.Path(a.out) / a.name
if P.exists():
    shutil.rmtree(P)
P.mkdir(parents=True)

for f in A.iterdir():
    if f.is_file() and f.name != "CKPT_STEP":
        shutil.copy2(f, P / f.name)

# pictures and character.yaml
tchar, cyaml = {}, {}
if T:
    if (T / "character.txt").exists():
        for line in (T / "character.txt").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                tchar[k.strip()] = v.strip()
    if (T / "character.yaml").exists():
        cyaml = yaml.safe_load((T / "character.yaml").read_text(encoding="utf-8")) or {}
image, portrait = tchar.get("image"), cyaml.get("portrait")
if image and T and (T / image).exists():
    shutil.copy2(T / image, P / image)
if portrait and T and (T / portrait).exists():
    shutil.copy2(T / portrait, P / portrait)
if a.image:
    image = pathlib.Path(a.image).name
    shutil.copy2(a.image, P / image)
if a.portrait:
    portrait = pathlib.Path(a.portrait).name
    shutil.copy2(a.portrait, P / portrait)

if not cyaml:
    if not a.lang:
        sys.exit("--lang is required when there is no --template (it picks the phonemizer)")
    cyaml = {"singer_type": "diffsinger", "text_file_encoding": "utf-8", "portrait_opacity": 0.67}
if a.lang:
    cyaml["default_phonemizer"] = PHONEMIZERS[a.lang]
if portrait:
    cyaml["portrait"] = portrait
(P / "character.yaml").write_text(yaml.safe_dump(cyaml, allow_unicode=True, sort_keys=False), encoding="utf-8")

info = {"name": a.singer, "image": image or "", "author": a.author or tchar.get("author", ""),
        "voice": tchar.get("voice", ""), "web": a.web or tchar.get("web", ""), "version": a.version}
(P / "character.txt").write_text("".join(f"{k}={v}\n" for k, v in info.items() if v), encoding="utf-8")

# dsdict.yaml: --dsdict, else the template's, else generated from the exported dictionary
if a.dsdict:
    shutil.copy2(a.dsdict, P / "dsdict.yaml")
elif T and (T / "dsdict.yaml").exists():
    shutil.copy2(T / "dsdict.yaml", P / "dsdict.yaml")
else:
    dicts = sorted(A.glob("dictionary*.txt"))
    if not dicts:
        sys.exit("no dictionary*.txt in the acoustic export; pass --dsdict")
    subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("make_dsdict.py")),
                    str(dicts[0]), str(P / "dsdict.yaml")], check=True)

for sub in ["dsdur", "dspitch"]:
    d = P / sub
    d.mkdir()
    for f in V.iterdir():
        if f.is_file():
            shutil.copy2(f, d / f.name)
    shutil.copy2(P / "dsdict.yaml", d / "dsdict.yaml")

voc = P / "dsvocoder"
voc.mkdir()
with zipfile.ZipFile(a.vocoder) as z:
    for n in z.namelist():
        if n != "oudep.yaml":
            z.extract(n, voc)

# validate: every file a config points at exists, and both models share one phoneme set
problems = []
for cfg in [P / "dsconfig.yaml", P / "dsdur/dsconfig.yaml", P / "dspitch/dsconfig.yaml"]:
    c = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    for k in ["phonemes", "languages", "acoustic", "linguistic", "dur", "pitch", "variance"]:
        if k in c and not (cfg.parent / c[k]).exists():
            problems.append(f"{cfg}: {k} -> {c[k]} missing")
vc = yaml.safe_load((voc / "vocoder.yaml").read_text(encoding="utf-8"))
if not (voc / vc["model"]).exists():
    problems.append("vocoder model missing")
aph = json.load(open(next(P.glob("*.phonemes.json")), encoding="utf-8"))
vph = json.load(open(next((P / "dsdur").glob("*.phonemes.json")), encoding="utf-8"))
if aph != vph:
    problems.append("acoustic / variance phoneme sets differ (were they trained with the same dictionary?)")
print("problems:", problems or "none")
if problems:
    raise SystemExit(1)

zp = P.parent / f"{a.name}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(P.parent))
print(zp, round(zp.stat().st_size / 1e6, 1), "MB")
for f in sorted(P.rglob("*")):
    print("  ", f.relative_to(P))

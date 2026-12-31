"""Dataset statistics: pitch range, phoneme counts and Japanese kana coverage, as charts + CSV.

Run it after forced alignment (step 5) to see what the recordings cover before training.
Reads <data>/segments/*.wav + *.lab and <data>/TextGrid/*.TextGrid and changes none of them.
Writes to --out (default <data>/stats):
  report.md            all charts on one page, as GitHub shows it (keep it next to the .svg files)
  report.html          the same page as a single file; opens offline, follows light/dark mode
  pitch_range.svg      sung seconds per note, low to high
  phoneme_counts.svg   how often each dictionary phoneme occurs, alphabetical
  kana_coverage.svg    kana table with counts (--lang ja only)
  pitch_hist.csv  segment_pitch.csv  phoneme_stats.csv  odd_phonemes.csv  kana_stats.csv
  f0.npz               pitch cache; a second run only processes new or changed wavs

Pitch comes from RMVPE (10 ms steps). It is counted only inside vowels (and ja N), without the
first and last 30 ms, on frames that are loud enough and within 3 semitones of that phoneme's
median. The seconds are therefore lower than the real singing time: use them to compare notes.

  python dataset_stats.py ~/diffsinger-work/myvoice --lang ja --dict dictionary-ja.txt
  python dataset_stats.py ~/diffsinger-work/myvoice --lang ja --dict dictionary-ja.txt --no_pitch   # seconds, no GPU

From Python:
  from dataset_stats import kana_stats, phoneme_stats, pitch_stats
  rows = kana_stats("myvoice/segments")          # list of dicts, same columns as the CSV

Requires: numpy, textgrid; for pitch also torch, librosa, soundfile and the DiffSinger repo with
checkpoints/rmvpe/model.pt (all in venv_ds).
"""
from __future__ import annotations

import argparse
import csv
import html
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DSVB_ROOT", Path.home() / "diffsinger-work"))
SILENCE = ("SP", "AP", "cl")
NOTES = "C C# D D# E F F# G G# A A# B".split()
FRAMES = 100  # pitch frames per second
FEW_PHONEME, FEW_KANA = 50, 20  # below this, a bar or cell is highlighted


def note_name(midi: float) -> str:
    m = int(round(midi))
    return f"{NOTES[m % 12]}{m // 12 - 1}"


# ---------------------------------------------------------------- kana
def _kana_table() -> list[tuple[str, str, str, int, int]]:
    """(group, kana, romaji, row, column) for every kana in the chart."""
    out = []
    plain = [("あいうえお", "a i u e o"), ("かきくけこ", "ka ki ku ke ko"), ("さしすせそ", "sa shi su se so"),
             ("たちつてと", "ta chi tsu te to"), ("なにぬねの", "na ni nu ne no"), ("はひふへほ", "ha hi fu he ho"),
             ("まみむめも", "ma mi mu me mo"), ("や ゆ よ", "ya - yu - yo"), ("らりるれろ", "ra ri ru re ro"),
             ("わ", "wa"), ("ん", "n")]
    voiced = [("がぎぐげご", "ga gi gu ge go"), ("ざじずぜぞ", "za ji zu ze zo"), ("だ  でど", "da - - de do"),
              ("ばびぶべぼ", "ba bi bu be bo"), ("ぱぴぷぺぽ", "pa pi pu pe po")]
    for group, rows in (("清音", plain), ("濁音、半濁音", voiced)):
        for r, (kana, romaji) in enumerate(rows):
            out += [(group, k, x, r, c) for c, (k, x) in enumerate(zip(kana, romaji.split())) if k != " "]
    for r, (k, x) in enumerate(zip("きしちにひみりぎじびぴ", "ky sh ch ny hy my ry gy j by py".split())):
        out += [("拗音", k + y, x + v, r, c) for c, (y, v) in enumerate(zip("ゃゅょ", "auo"))]
    return out


KANA = _kana_table()
# Other spellings of the same sound. whisper_lab.py already writes を as o, ぢ as ji, づ as zu;
# "wo" stays outside the table because the dictionary sings it as w+o (ウォ).
SAME = {"N": "n", "nn": "n", "si": "shi", "hu": "fu", "zi": "ji", "dzu": "zu",
        **{f"{a}y{v}": b + v for a, b in (("j", "j"), ("z", "j"), ("s", "sh")) for v in "auo"}}


def kana_stats(segments) -> list[dict]:
    """Count kana in every .lab of a folder. Syllables outside the table get group 表外."""
    count, segs = Counter(), defaultdict(set)
    for lab in sorted(Path(segments).glob("*.lab")):
        for s in lab.read_text(encoding="utf-8").split():
            s = SAME.get(s, s)
            count[s] += 1
            segs[s].add(lab.stem)
    rows = [{"group": g, "kana": k, "romaji": x, "count": count[x], "segments": len(segs[x])}
            for g, k, x, _, _ in KANA]
    known = {x for _, _, x, _, _ in KANA} | set(SILENCE)
    return rows + [{"group": "表外", "kana": "", "romaji": s, "count": c, "segments": len(segs[s])}
                   for s, c in count.most_common() if s not in known]


# ---------------------------------------------------------------- phonemes
def read_dict(path) -> list[list[str]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.split("\t")[1].split() for ln in lines if "\t" in ln]


def vowels_of(entries: list[list[str]], lang: str) -> set[str]:
    """Phonemes that carry pitch: ARPABET vowels for en, otherwise whatever ends a syllable."""
    if lang == "en":
        return {p for e in entries for p in e if p[0] in "aeiou"}
    return {e[-1] for e in entries if e} - set(SILENCE)


def read_alignment(textgrids) -> dict[str, list[tuple[str, float, float]]]:
    """{segment name: [(phoneme, start, end), ...]}"""
    import textgrid

    out = {}
    for p in sorted(Path(textgrids).glob("*.TextGrid")):
        tiers = {t.name: t for t in textgrid.TextGrid.fromFile(str(p))}
        if "phones" not in tiers:
            raise SystemExit(f"{p}: no 'phones' tier")
        out[p.stem] = [(iv.mark.split("/")[-1] or "SP", iv.minTime, iv.maxTime) for iv in tiers["phones"]]
    return out


def phoneme_stats(align: dict, entries: list[list[str]], vowels: set[str]) -> tuple[list[dict], list[dict]]:
    """Per-phoneme counts and lengths (dictionary phonemes that never occur included), and odd lengths."""
    durs, segs, odd = defaultdict(list), defaultdict(set), []
    for name, phones in align.items():
        for p, a, b in phones:
            d = b - a
            durs[p].append(d)
            segs[p].add(name)
            if p not in ("SP", "AP") and (d < .02 or (p not in vowels and d > .5) or d > 6):
                odd.append({"segment": name, "phoneme": p, "start": round(a, 2), "sec": round(d, 3)})
    rows = []
    for p in sorted({x for e in entries for x in e} | set(durs) | {"SP", "AP"}, key=lambda s: (s.lower(), s)):
        d = np.array(durs.get(p, []))
        med, p5, p95 = (round(1000 * float(x)) for x in np.percentile(d, [50, 5, 95])) if len(d) else ("", "", "")
        rows.append({"phoneme": p, "count": len(d), "segments": len(segs.get(p, ())), "total_sec": round(d.sum(), 1),
                     "median_ms": med, "p5_ms": p5, "p95_ms": p95})
    return rows, odd


# ---------------------------------------------------------------- pitch
def extract_f0(wavs: list[Path], cache: Path, ds: Path, device: str | None = None) -> dict[str, np.ndarray]:
    """RMVPE pitch (Hz, 0 = unvoiced) and level (dB) per wav, shape (2, frames). Cached in an .npz."""
    f0 = {}
    if cache.is_file():
        with np.load(cache) as z:
            f0 = {k: z[k] for k in z.files}
    cached_at = cache.stat().st_mtime if cache.is_file() else 0
    todo = [w for w in wavs if w.stem not in f0 or w.stat().st_mtime > cached_at]
    if todo:
        import librosa
        import soundfile as sf
        import torch

        model_path = ds / "checkpoints/rmvpe/model.pt"
        if not model_path.is_file():
            raise SystemExit(f"RMVPE model not found: {model_path} (set --ds, or use --no_pitch)")
        sys.path.insert(0, str(ds))
        from modules.pe.rmvpe.inference import RMVPE

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = RMVPE(str(model_path), device=device)

        def load(p):
            y, sr = sf.read(str(p), dtype="float32", always_2d=True)
            y = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=16000)
            rms = librosa.feature.rms(y=y, frame_length=640, hop_length=160)[0]
            return p.stem, y, 20 * np.log10(rms + 1e-7)

        with ThreadPoolExecutor(8) as ex, torch.no_grad():
            for i in range(0, len(todo), 64):  # small blocks keep memory low
                for name, y, db in ex.map(load, todo[i:i + 64]):
                    hz = np.asarray(model.infer_from_audio(y, sample_rate=16000), dtype=np.float32).squeeze()
                    n = min(len(hz), len(db))
                    f0[name] = np.stack([hz[:n], db[:n]]).astype(np.float32)
                print(f"pitch: {min(i + 64, len(todo))}/{len(todo)} segments ({device})", flush=True)
        tmp = cache.with_name(cache.stem + ".tmp.npz")
        np.savez_compressed(tmp, **f0)
        tmp.replace(cache)
    return {w.stem: f0[w.stem] for w in wavs}


def pitch_stats(align: dict, f0: dict, vowels: set[str], min_db: float = -45) -> tuple[list[dict], list[dict], np.ndarray]:
    """Seconds per note (split by vowel), pitch range per segment, and every accepted frame in MIDI."""
    frames, owner, segs, order = [], [], [], sorted(vowels)
    for name, phones in align.items():
        if name not in f0:
            continue
        hz, db = f0[name]
        midi = np.where(hz > 0, 69 + 12 * np.log2(np.maximum(hz, 1e-3) / 440), np.nan)
        mine = []
        for p, start, end in phones:
            if p not in vowels:
                continue
            a, b = int(round((start + .03) * FRAMES)), int(round((end - .03) * FRAMES))
            m, level = midi[a:b], db[a:b]
            if len(m) < 5 or not np.isfinite(m).any():
                continue
            ok = m[np.isfinite(m) & (level > min_db) & (np.abs(m - np.nanmedian(m)) < 3)]
            mine.append(ok)
            owner.append(np.full(len(ok), order.index(p)))
        got = np.concatenate(mine) if mine else np.array([])
        frames += mine
        if len(got):
            q = np.percentile(got, [5, 50, 95])
            segs.append({"name": name, **{k: round(float(x), 1) for k, x in zip(("midi_p5", "midi_median", "midi_p95"), q)},
                         **{k: note_name(x) for k, x in zip(("low", "median", "high"), q)},
                         "voiced_sec": round(len(got) / FRAMES, 2)})
    if not frames or not sum(map(len, frames)):
        return [], [], np.array([])
    allf, own = np.concatenate(frames), np.concatenate(owner)
    near = np.round(allf).astype(int)
    rows = []
    for m in range(near.min(), near.max() + 1):
        k = near == m
        rows.append({"note": note_name(m), "midi": m, "seconds": round(int(k.sum()) / FRAMES, 2),
                     **{v: round(int((k & (own == i)).sum()) / FRAMES, 2) for i, v in enumerate(order)}})
    return rows, segs, allf


# ---------------------------------------------------------------- charts (plain SVG, no plotting library)
LIGHT = {"bg": "#ffffff", "ink": "#191919", "soft": "#666666", "hit": "#257de0", "mute": "#b9b9b9", "axis": "#9c9c9c"}
DARK = {"bg": "#191919", "ink": "#efefef", "soft": "#9c9c9c", "hit": "#338ced", "mute": "#5c5c5c", "axis": "#7a7a7a"}
FONT = "system-ui,'Noto Sans TC','Noto Sans CJK TC','Microsoft JhengHei','Hiragino Sans','Yu Gothic',sans-serif"


def _text(x, y, s, size=12, fill="soft", anchor="start", bold=False) -> str:
    weight = " font-weight='600'" if bold else ""
    return (f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='var(--{fill})' text-anchor='{anchor}'{weight}>"
            f"{html.escape(str(s))}</text>")


def _rect(x, y, w, h, fill, tip="", opacity=1.0, rx=2) -> str:
    return (f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' rx='{rx}' fill='var(--{fill})' "
            f"fill-opacity='{opacity}'>" + (f"<title>{html.escape(tip)}</title>" if tip else "") + "</rect>")


def _line(x1, x2, y1, y2, color="axis") -> str:
    return f"<line x1='{x1:.1f}' x2='{x2:.1f}' y1='{y1:.1f}' y2='{y2:.1f}' stroke='var(--{color})'/>"


def _svg(height, title, subtitle, body, width=760) -> str:
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' "
            f"aria-label='{html.escape(title, quote=True)}' font-family=\"{FONT}\">"
            + _text(20, 26, title, 16, "ink", bold=True) + _text(20, 48, subtitle) + "".join(body) + "</svg>")


def pitch_chart(rows: list[dict], few_sec: float = 20) -> str:
    """Bars per note. Blue = the six neighbouring semitones with the most singing."""
    while rows and rows[0]["seconds"] < .1:  # stray detections at the edges
        rows = rows[1:]
    while rows and rows[-1]["seconds"] < .1:
        rows = rows[:-1]
    if not rows:
        return _svg(80, "沒有可用的音高", "所有音高都不到 0.1 秒", [])
    sec = [r["seconds"] for r in rows]
    total, peak, n = sum(sec), max(sec), len(sec)
    span = min(6, n)
    core = max(range(n - span + 1), key=lambda i: sum(sec[i:i + span]))
    lo = next(i for i, s in enumerate(sec) if s >= min(few_sec, peak))  # first and last well-covered note
    hi = n - 1 - next(i for i, s in enumerate(sec[::-1]) if s >= min(few_sec, peak))
    width = max(760, 40 + 24 * n)
    band, base = (width - 40) / n, 320
    body = []
    for i, r in enumerate(rows):
        x, h, s = 20 + i * band, r["seconds"] / peak * 210, r["seconds"]
        body.append(_rect(x + 2, base - h, band - 4, h, "hit" if core <= i < core + span else "mute",
                          f"{r['note']}：{s:.1f} 秒，占 {s / total:.1%}"))
        body.append(_text(x + band / 2, base - h - 5, f"{s:.1f}" if s < 10 else f"{s:.0f}", 10, "ink", "middle"))
        body.append(_text(x + band / 2, base + 16, r["note"], 10, "soft", "middle"))
    body.append(_line(20, width - 20, base, base))
    for a, b, anchor in ((0, lo, "start"), (hi + 1, n, "end")):  # thin ends of the range
        if b > a:
            x1, x2 = 20 + a * band, 20 + b * band
            y = base - max(sec[a:b]) / peak * 210 - 30
            body += [_line(x1, x2, y, y), _text(x1 if anchor == "start" else x2, y - 8, f"不到 {few_sec:g} 秒", 11, "soft", anchor)]
    body.append(_text(width / 2, 362, "音高（低 → 高）", 11, "soft", "middle"))
    names = f"{rows[core]['note']} 到 {rows[core + span - 1]['note']}"
    sub = f"各音高的有效演唱秒數，由低到高。{names} 占 {sum(sec[core:core + span]) / total:.0%}"
    if hi + 1 < n:
        sub += f"，{rows[hi + 1]['note']} 以上合計 {sum(sec[hi + 1:]):.0f} 秒"
    if lo:
        sub += f"，{rows[lo - 1]['note']} 以下合計 {sum(sec[:lo]):.0f} 秒"
    return _svg(375, f"音高集中在 {names}", sub, body, width)


def phoneme_chart(rows: list[dict]) -> str:
    """Horizontal bars, alphabetical. Blue = fewer than FEW_PHONEME occurrences."""
    rows = [r for r in rows if r["phoneme"] not in ("SP", "AP")]
    peak = max((r["count"] for r in rows), default=0) or 1
    few, none = (sum(r["count"] < lim for r in rows) for lim in (FEW_PHONEME, 1))
    body = [_text(48, 76, "音素", 11, anchor="end"), _text(60, 76, "出現次數", 11), _text(740, 76, "長度中位數", 11, anchor="end")]
    for i, r in enumerate(rows):
        y, w, low = 92 + i * 18, r["count"] / peak * 520, r["count"] < FEW_PHONEME
        ms = f"{r['median_ms']} ms" if r["count"] else "–"
        body.append(_text(48, y + 10, r["phoneme"], 12, "ink", "end", low))
        if r["count"]:
            body.append(_rect(60, y, max(w, 1.5), 12, "hit" if low else "mute",
                              f"{r['phoneme']}：{r['count']:,} 次，長度中位數 {ms}"))
        body += [_text(67 + w, y + 10, f"{r['count']:,}", 11, "ink", bold=low), _text(740, y + 10, ms, 11, anchor="end")]
    end = 92 + len(rows) * 18
    body.append(_line(60, 60, 88, end))
    sub = f"共 {sum(r['count'] for r in rows):,} 個音素；粗體與藍色為不到 {FEW_PHONEME} 次"
    title = f"{len(rows)} 種音素中，{few} 種不到 {FEW_PHONEME} 次" + (f"，其中 {none} 種沒有出現" if none else "")
    return _svg(end + 18, title, sub, body)


def kana_chart(rows: list[dict]) -> str:
    """Kana table. Strong blue = never sung, light blue = fewer than FEW_KANA times."""
    count = {r["romaji"]: r["count"] for r in rows}
    left, cell = {"清音": 20, "濁音、半濁音": 290, "拗音": 560}, {"清音": 48, "濁音、半濁音": 48, "拗音": 60}
    body = [_text(x, 84, g) for g, x in left.items()]
    missing = Counter()
    for g, k, x, r, c in KANA:
        n, w = count.get(x, 0), cell[g]
        missing[g] += n == 0
        px, py = left[g] + c * w, 96 + r * 36
        body.append(_rect(px, py, w - 3, 33, "hit" if n < FEW_KANA else "mute", f"{k}：{n:,} 次",
                          .6 if n == 0 else .2 if n < FEW_KANA else .3, 3))
        body += [_text(px + (w - 3) / 2, py + 15, k, 13, "ink", "middle", n == 0),
                 _text(px + (w - 3) / 2, py + 28, f"{n:,}", 10, "ink", "middle")]
    for i, (fill, op, label) in enumerate((("hit", .6, "沒有出現"), ("hit", .2, f"1 到 {FEW_KANA - 1} 次"), ("mute", .3, f"{FEW_KANA} 次以上"))):
        body += [_rect(290, 320 + 26 * i, 18, 14, fill, opacity=op, rx=3), _text(316, 332 + 26 * i, label)]
    full = "、".join(g for g in left if not missing[g])
    gaps = "，".join(f"{g}缺 {missing[g]} 個" for g in left if missing[g])
    title = "，".join(filter(None, (f"{full}齊全" if full else "", gaps)))
    low = sum(0 < count.get(x, 0) < FEW_KANA for _, _, x, _, _ in KANA)
    sub = f"{len(KANA)} 個假名中，{sum(missing.values())} 個沒有出現，{low} 個只出現 1 到 {FEW_KANA - 1} 次"
    return _svg(505, title, sub, body)


def save_svg(path: Path, svg: str) -> None:
    """Standalone file: light colours on a white background, so it can go into any document."""
    svg = re.sub(r"var\(--(\w+)\)", lambda m: LIGHT[m[1]], svg)
    path.write_text(svg.replace("<text", f"<rect width='100%' height='100%' fill='{LIGHT['bg']}'/><text", 1), encoding="utf-8")


def save_report(path: Path, title: str, summary: list[str], charts: list[tuple[str, str, str, str]]) -> None:
    def colours(c):
        return "".join(f"--{k}:{v};" for k, v in c.items())

    css = (f":root{{color-scheme:light dark;{colours(LIGHT)}}}@media(prefers-color-scheme:dark){{:root{{{colours(DARK)}}}}}"
           f"body{{background:var(--bg);color:var(--ink);font:16px/1.7 {FONT};max-width:820px;margin:0 auto;padding:32px 16px}}"
           "h1{font-size:26px}h2{font-size:20px;margin-top:48px}figure{margin:0;overflow-x:auto}svg{width:100%;min-width:640px}"
           "p{color:var(--soft);font-size:14px}a{color:var(--hit)}")
    parts = [f"<h2>{h}</h2><figure>{svg}</figure><p>{html.escape(note)}資料：<a href='{f}'>{f}</a></p>" for h, svg, note, f in charts]
    path.write_text(f"<!DOCTYPE html><html lang='zh-Hant'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
                    f"<title>{html.escape(title)}</title><style>{css}</style><h1>{html.escape(title)}</h1><ul>"
                    + "".join(f"<li>{html.escape(s)}</li>" for s in summary) + "</ul>" + "".join(parts) + "</html>", encoding="utf-8")


def save_markdown(path: Path, title: str, summary: list[str], charts: list[tuple[str, str, str, str]], files: list[str]) -> None:
    """GitHub-flavoured Markdown; the charts are the .svg files in the same folder."""
    parts = [f"# {title}", "\n".join(f"- {s}" for s in summary)]
    for (heading, _, note, data), svg in zip(charts, files):
        parts += [f"## {heading}", f"![{heading}]({svg})", f"{note}資料：[{data}]({data})"]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def save_csv(path: Path, rows: list[dict], header: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel then reads the kana correctly
        w = csv.DictWriter(f, list(rows[0]) if rows else header.split())
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- command line
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="singer folder with segments/ and TextGrid/")
    ap.add_argument("--dict", type=Path, required=True, help="the dictionary used for alignment")
    ap.add_argument("--lang", choices=("ja", "zh", "en"), default="ja")
    ap.add_argument("--out", type=Path, help="output folder (default <data>/stats)")
    ap.add_argument("--name", help="name in the report title (default: folder name)")
    ap.add_argument("--no_pitch", action="store_true", help="skip pitch (no GPU or RMVPE needed)")
    ap.add_argument("--min_sec", type=float, default=20, help="mark the ends of the range below this many seconds")
    ap.add_argument("--min_db", type=float, default=-45, help="ignore quieter pitch frames")
    ap.add_argument("--ds", type=Path, default=ROOT / "DiffSinger", help="DiffSinger repo (for RMVPE)")
    ap.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    a = ap.parse_args()

    segments, name = a.data / "segments", a.name or a.data.resolve().name
    if not a.dict.is_file():
        raise SystemExit(f"dictionary not found: {a.dict}")
    align = read_alignment(a.data / "TextGrid")
    if not align:
        raise SystemExit(f"no .TextGrid files in {a.data / 'TextGrid'}: run the alignment step first")
    out = a.out or a.data / "stats"
    out.mkdir(parents=True, exist_ok=True)
    labs = {p.stem for p in segments.glob("*.lab")}
    if labs != set(align):
        print(f"warning: {len(labs - set(align))} .lab without TextGrid, {len(set(align) - labs)} TextGrid without .lab")

    entries = read_dict(a.dict)
    vowels = vowels_of(entries, a.lang)
    phones, odd = phoneme_stats(align, entries, vowels)
    save_csv(out / "phoneme_stats.csv", phones, "phoneme count")
    save_csv(out / "odd_phonemes.csv", odd, "segment phoneme start sec")
    sec = {r["phoneme"]: r["total_sec"] for r in phones}
    breaths = next(r["count"] for r in phones if r["phoneme"] == "AP")
    summary = [f"{len(align):,} 句，共 {sum(sec.values()) / 60:.1f} 分鐘；扣除靜音與換氣後 "
               f"{sum(v for p, v in sec.items() if p not in ('SP', 'AP')) / 60:.1f} 分鐘",
               f"換氣 {breaths:,} 次，共 {sec['AP'] / 60:.1f} 分鐘"]
    total = sum(r["count"] for r in phones if r["phoneme"] not in ("SP", "AP"))
    charts, chart_files = [], {}

    if not a.no_pitch:
        wavs = [p for p in sorted(segments.glob("*.wav")) if p.stem in align]
        if len(wavs) < len(align):
            print(f"warning: {len(align) - len(wavs)} TextGrid without wav, not in the pitch statistics")
        f0 = extract_f0(wavs, out / "f0.npz", a.ds.resolve(), a.device)
        hist, per_seg, frames = pitch_stats(align, f0, vowels, a.min_db)
        save_csv(out / "pitch_hist.csv", hist, "note midi seconds")
        save_csv(out / "segment_pitch.csv", per_seg, "name midi_p5 midi_median midi_p95 low median high voiced_sec")
        if len(frames):
            q = [note_name(x) for x in np.percentile(frames, [5, 50, 95])]
            summary.append(f"中間 90% 的音高落在 {q[0]} 到 {q[2]}，中位數 {q[1]}（有效音高 {len(frames) / FRAMES / 60:.1f} 分鐘）")
        chart_files["pitch_range.svg"] = svg = pitch_chart(hist, a.min_sec)
        charts.append(("音域分布", svg, "只計入母音中段穩定的音高，秒數少於實際演唱時間，適合比較分布。", "pitch_hist.csv"))

    summary.append(f"音素 {total:,} 個，其中 {len(odd):,} 個長度異常（{len(odd) / max(total, 1):.1%}，多數是短於 20 毫秒，見 odd_phonemes.csv）")
    chart_files["phoneme_counts.svg"] = svg = phoneme_chart(phones)
    charts.append(("音素分布", svg, "按字母順序，不含換氣 AP 與靜音 SP。", "phoneme_stats.csv"))

    if a.lang == "ja":
        kana = kana_stats(segments)
        save_csv(out / "kana_stats.csv", kana, "group kana romaji count segments")
        missing = [r["kana"] for r in kana if r["group"] != "表外" and not r["count"]]
        summary.append("沒有出現的假名：" + ("、".join(missing) or "無"))
        extra = sum(r["count"] for r in kana if r["group"] == "表外")
        chart_files["kana_coverage.svg"] = svg = kana_chart(kana)
        charts.append(("五十音覆蓋", svg, f"歌詞標記裡「を」寫作 o、「ぢ」「づ」寫作 ji、zu，因此計入「お」「じ」「ず」；ファ、ティ等外來語音共 {extra} 次，不在表內。", "kana_stats.csv"))

    for file, svg in chart_files.items():
        save_svg(out / file, svg)
    title = f"{name} 資料集統計"
    save_report(out / "report.html", title, summary, charts)
    save_markdown(out / "report.md", title, summary, charts, list(chart_files))
    print("\n".join(summary))
    print(f"written: {out / 'report.md'} and report.html")


if __name__ == "__main__":
    main()
